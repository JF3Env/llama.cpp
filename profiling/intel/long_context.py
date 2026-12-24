#!/usr/bin/env python3
"""Runs conversations of a coding agent up to a full context, and checks each request.

The conversations grow with source files, in large and in small steps, and the answers are generated in between. So the
caches, the recorded graphs and the buffers pass every size on the way, in the order of a real session. Build numbers are hidden
between the files, and each question asks for one of them, so a wrong attention at any depth shows in the answers.

    source /opt/intel/oneapi/setvars.sh
    python3 -B profiling/intel/long_context.py --bin build/bin -m model.gguf -d drafter.gguf --text 'src/*.cpp' 'common/*.cpp' \\
        --steps 20000:300 900 40@2.5 b/12000 a/700+b/700

A step is [SESSION/]NEW[:GENERATED][@SECONDS]: a request with NEW more tokens and an answer of GENERATED tokens. With
@SECONDS the client closes the connection after that time, in the middle of the prompt or of the answer. Steps that are
joined with + run at the same time. --until N repeats the steps until a session has a context of N tokens.

Each line has the size of the context, the new tokens and their speed, the speed of the answer, and what the drafter did.
The exit code is 1 if the server stops or hangs, if the kernel reports a fault of the GPU, if an answer is wrong, or if the
target refuses all that the drafter drafts.
"""

import argparse
import atexit
import concurrent.futures
import glob
import http.client
import itertools
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

SERVER_ARGS = """--host 127.0.0.1 -b 512 -ub 512 -np 1 -t 10 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -lzm off --jinja""".split()
DRAFT_ARGS = "-ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-vocab 0 --spec-draft-p-path 0.25".split()
SERVER_ENV = {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
    "MKL_CBWR": "AUTO",
    "SYCL_CACHE_PERSISTENT": "1",
    "GGML_SYCL_ENABLE_GRAPH": "1",
    "GGML_SYCL_GRAPH_EVICTION_TIMEOUT": "86400",
}
GPU_FAULTS = ("CAT error", "Engine reset", "Timedout job", "Fault response")
STEP = re.compile(r"(?:(?P<session>\w+)/)?(?P<new>\d+)(?::(?P<answer>\d+))?(?:@(?P<seconds>[\d.]+))?")


class ServerError(Exception):
    pass


class Server:
    def __init__(self, args):
        self.port = args.port
        self.timeout = args.timeout
        self.log = open(args.log, "w")
        command = [os.path.join(args.bin, "llama-server"), "-m", args.model, "-c", str(args.ctx), "--port", str(args.port), *SERVER_ARGS]
        command += (["-md", args.draft, *DRAFT_ARGS] if args.draft else []) + args.server_args
        env = {**os.environ, **SERVER_ENV, **dict(e.split("=", 1) for e in args.env)}
        env["LD_LIBRARY_PATH"] = os.path.abspath(args.bin) + ":" + env.get("LD_LIBRARY_PATH", "")
        self.started = time.time()
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        atexit.register(self.stop)

    def wait(self):
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)
                return
            except (urllib.error.URLError, OSError):
                self.check()
                if time.time() - self.started > 300:
                    raise ServerError("the server did not start")
                time.sleep(0.5)

    def check(self):
        code = self.process.poll()
        if code is not None:
            raise ServerError(f"the server stopped with {signal.Signals(-code).name if code < 0 else code}")

    def post(self, path, body):
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(request, timeout=self.timeout))
        except urllib.error.HTTPError as e:
            raise ServerError(f"HTTP {e.code}: {e.read()[:300]}")
        except (urllib.error.URLError, OSError) as e:
            time.sleep(1)
            self.check()
            raise ServerError(f"no answer in {self.timeout} s: {e}")

    def post_and_leave(self, path, body, seconds):
        """Closes the connection after some seconds. Returns the text of the answer up to there."""
        text = ""
        end = time.time() + seconds
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=seconds)
        try:
            connection.request("POST", path, json.dumps({**body, "stream": True}), {"Content-Type": "application/json"})
            response = connection.getresponse()
            while time.time() < end:
                line = response.readline()
                if not line or b"[DONE]" in line:
                    break
                if line.startswith(b"data: "):
                    choices = json.loads(line[6:]).get("choices") or [{}]
                    text += choices[0].get("delta", {}).get("content") or ""
        except OSError:
            pass
        connection.close()
        self.check()
        return text

    def gpu_faults(self):
        out = subprocess.run(["journalctl", "-k", "-o", "cat", "--no-pager", "--since", f"@{int(self.started)}"],
                             capture_output=True, text=True).stdout
        return sum(any(f in line for f in GPU_FAULTS) for line in out.splitlines())

    def stop(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class Files:
    """Source files as text with a known number of tokens, with a build number between the parts."""

    def __init__(self, server, patterns, seed, prefix):
        self.server = server
        self.random = random.Random(seed)
        self.prefix = prefix
        names = sorted(n for p in patterns for n in glob.glob(p, recursive=True) if os.path.isfile(n))
        self.random.shuffle(names)
        self.names = iter(names)
        self.rest = []
        self.numbers = []

    def tokens(self, n):
        while len(self.rest) < n:
            name = next(self.names, None)
            if name is None:
                raise SystemExit("not enough text: name more files with --text")
            text = f"\n// file: {name}\n" + open(name, errors="replace").read()
            self.rest += self.server.post("/tokenize", {"content": text})["tokens"]
        part, self.rest = self.rest[:n], self.rest[n:]
        return self.server.post("/detokenize", {"tokens": part})["content"]

    def part(self, n):
        """About n tokens of source code with a new build number at a random place."""
        name, number = f"module-{self.prefix}{len(self.numbers) + 1:03d}", self.random.randrange(100000, 1000000)
        self.numbers.append((name, number))
        before = self.random.randrange(max(1, n))
        return f"{self.tokens(before)}\n// The build number of {name} is {number}.\n{self.tokens(n - before)}"


class Session:
    """One conversation. Its modules have its name, so the text of another conversation shows in its answers."""

    def __init__(self, server, args, name):
        self.server = server
        self.args = args
        self.name = name
        self.files = Files(server, args.text, f"{args.seed}{name}", name)
        self.messages = [{"role": "system", "content": "You are a careful programming assistant. Answer briefly."}]
        self.open = None  # the question without an answer, after a request that was left

    def request(self, new_tokens, n_answer, seconds):
        args = self.args
        text = self.files.part(new_tokens) if new_tokens >= 100 else ""
        asked, number = self.open or self.files.random.choice(self.files.numbers)
        question = f"{text}\n\nWhat is the build number of {asked}? Give the number first. Then explain in detail what one of the functions above does."
        self.messages.append({"role": "user", "content": question})
        body = {
            "messages": self.messages, "max_tokens": n_answer, "temperature": args.temperature, "seed": args.seed,
            "chat_template_kwargs": {"enable_thinking": args.thinking}, "cache_prompt": True,
        }
        self.open = (asked, number) if seconds else None
        if seconds:
            answer = self.server.post_and_leave("/v1/chat/completions", body, seconds)
            if answer:
                self.messages.append({"role": "assistant", "content": answer})
            print(f"{self.name} | left after {seconds} s with {len(answer)} characters of an answer", flush=True)
            return {"session": self.name, "new_tokens": new_tokens, "left_after": seconds, "ok": True}

        answer = self.server.post("/v1/chat/completions", body)
        message = answer["choices"][0]["message"]
        content = message.get("content") or ""
        self.messages.append({"role": "assistant", "content": content})

        t = answer["timings"]
        drafted, accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        rounds = max(1, t["predicted_n"] - accepted)
        right = str(number) in content + (message.get("reasoning_content") or "")
        dead = drafted >= 50 and accepted < 0.02 * drafted
        result = {
            "session": self.name, "context": t.get("cache_n", 0) + t["prompt_n"] + t["predicted_n"], "prompt_n": t["prompt_n"],
            "prompt_tps": t["prompt_per_second"], "predicted_n": t["predicted_n"], "tps": t["predicted_per_second"],
            "ms_per_round": t["predicted_ms"] / rounds, "tokens_per_round": t["predicted_n"] / rounds, "drafted": drafted, "accepted": accepted,
            "asked": asked, "right": right, "text": content, "ok": right and not dead,
        }
        print(f"{self.name} {result['context']:7d} tokens | {result['prompt_n']:6d} new, {result['prompt_tps']:5.0f} tok/s | "
              f"{result['predicted_n']:4d} generated, {result['tps']:5.1f} tok/s, {result['ms_per_round']:5.2f} ms per round, "
              f"{result['tokens_per_round']:4.2f} tokens per round, {accepted}/{drafted} accepted{' (DEAD DRAFTER)' if dead else ''} | "
              f"{asked} of {len(self.files.numbers)}: {'right' if right else 'WRONG'}", flush=True)
        return result


def run(args):
    steps = [[STEP.fullmatch(part) for part in step.split("+")] for step in args.steps]
    if not all(all(step) for step in steps):
        raise SystemExit("a step is [SESSION/]NEW[:GENERATED][@SECONDS]")
    server = Server(args)
    sessions = {}
    results = []
    problems = []
    try:
        server.wait()
        for step in itertools.cycle(steps) if args.until else steps:
            requests = []
            for part in step:
                name = part["session"] or "a"
                if name not in sessions:
                    sessions[name] = Session(server, args, name)
                requests.append((sessions[name], int(part["new"]), int(part["answer"] or args.answer), float(part["seconds"] or 0)))
            with concurrent.futures.ThreadPoolExecutor(len(requests)) as pool:
                results += pool.map(lambda r: r[0].request(*r[1:]), requests)
            if args.until and results[-1].get("context", 0) >= args.until:
                break
    except ServerError as e:
        problems.append(str(e))
    n_wrong = sum(not r["ok"] for r in results)
    if n_wrong:
        problems.append(f"{n_wrong} of {len(results)} requests with a wrong answer or a dead drafter")
    faults = server.gpu_faults()
    if faults:
        problems.append(f"{faults} lines about GPU faults in the kernel log")
    server.stop()
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"bin": args.bin, "model": args.model, "env": args.env, "server_args": args.server_args, "problems": problems, "requests": results}, f, indent=1)
    print("FAILED: " + "; ".join(problems) if problems else f"passed: {len(results)} requests")
    return 1 if problems else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", required=True, help="directory of llama-server")
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("-d", "--draft", help="without it the server runs without a drafter")
    parser.add_argument("--text", nargs="+", required=True, help="patterns of the source files")
    parser.add_argument("--steps", nargs="+", required=True, help="the requests, see above")
    parser.add_argument("--until", type=int, default=0, help="repeat the steps until a context has this size")
    parser.add_argument("--answer", type=int, default=300, help="tokens of an answer")
    parser.add_argument("--ctx", type=int, default=409600)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking", action="store_true", help="let the model think before it answers")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--port", type=int, default=18931)
    parser.add_argument("--timeout", type=int, default=400, help="seconds for one request")
    parser.add_argument("--env", nargs="*", default=[], help="more settings NAME=VALUE for the server")
    parser.add_argument("--log", default="long-context.log")
    parser.add_argument("--out", help="JSON file for the results")
    parser.add_argument("server_args", nargs="*", help="more arguments of the server, after --")
    sys.exit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
