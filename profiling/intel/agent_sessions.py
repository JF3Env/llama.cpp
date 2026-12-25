#!/usr/bin/env python3
"""Sessions of a coding agent as such a client makes them, for a check of each generated token with rescore.cpp.

    agent_sessions.py -m MODEL -d DRAFTER BIN_DIR OUT.jsonl [--sessions NAME:TOKENS[:drop] ...] [--turns N] [--cancel P] [-- server args]

Each session starts with source files of TOKENS tokens and a task. The model calls tools, the files are really read, and it goes on. The
sessions run at the same time on one slot, so the server moves them between the card and the host memory. With a chance of P a request is
left in the middle of the answer, as a user does, and the session goes on with another message. With "drop" the client does not send the
reasoning of earlier answers back, so each prompt leaves the tokens in the memory at the start of the last answer.
"""
import argparse, concurrent.futures, http.client, json, os, pathlib, random, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
AGENT = json.loads((ROOT / "profiling/intel/coding_agent.json").read_text())
ENV = {"ONEAPI_DEVICE_SELECTOR": "level_zero:0", "MKL_CBWR": "AUTO", "SYCL_CACHE_PERSISTENT": "1", "GGML_SYCL_ENABLE_GRAPH": "1", "GGML_SYCL_GRAPH_EVICTION_TIMEOUT": "86400"}
# with --chat-input-special the ids of a prompt can be made again from its text
ARGS = ("-c 409600 -b 512 -ub 512 -np 1 -t 10 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -lzm off --cache-ram 20480 --jinja --chat-input-special -ngld 99 -ctkd q8_0 -ctvd q8_0 "
        "--spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-vocab 0 --spec-draft-p-path 0.25 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0").split()
TASKS = [
    "Read tools/server/server-queue.cpp and explain how the queue wakes its workers. Look for races. Read all files that you need, one after the other.",
    "Find out how a state of the recurrent memory is saved and restored (src/llama-memory-recurrent.cpp and its callers). Is there a case in which a restored state is not complete? Read the code before you answer.",
    "Look at common/sampling.cpp and tell me in which order the samplers run and where the grammar comes in. Quote the lines.",
    "Review ggml/src/ggml-sycl/dense.cpp and its kernels. Is there a way to read out of bounds? Look at each function.",
    "Explique em portugues como o servidor escolhe o slot de uma requisicao e quando ele guarda o estado na memoria RAM. Leia o codigo em tools/server antes.",
    "Write a design for a unit test of common/ngram-map.cpp. Read the file and the existing tests first, then list the cases with their expected results.",
]
MORE = [
    "Go on. Check one more file that you have not read yet, and correct what you said if it was wrong.",
    "Are you sure? Show the lines that prove it, and look for a counterexample.",
    "Now think about what happens with two requests at the same time.",
    "Resuma o que voce descobriu ate agora, em portugues, com os nomes das funcoes.",
    "What would you change first? Read the callers before you answer.",
]


def run_tool(name, a):
    """Reads really happen, below the root of the repository. Nothing is written or executed."""
    def inside(p):
        p = pathlib.Path(p)
        p = (p if p.is_absolute() and str(p).startswith(str(ROOT)) else ROOT / str(p).lstrip("/")).resolve()
        return p if str(p).startswith(str(ROOT)) and "results" not in p.parts else ROOT
    try:
        if name == "read":
            p = inside(a["filePath"])
            if p.is_dir():
                return "\n".join(sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())[:200])
            lines, first = p.read_text(errors="replace").splitlines(), max(1, int(a.get("offset") or 1))
            n = min(int(a.get("limit") or 400), 400)
            return "\n".join(f"{first + i}: {line[:400]}" for i, line in enumerate(lines[first - 1:first - 1 + n])) + f"\n(lines {first} to {min(len(lines), first - 1 + n)} of {len(lines)})"
        if name == "glob":
            return "\n".join(str(p.relative_to(ROOT)) for p in sorted(inside(a.get("path") or ".").glob(a["pattern"]))[:80] if "results" not in p.parts) or "no files"
        if name == "grep":
            out = subprocess.run(["git", "grep", "-nIE", a["pattern"], "--", *([a["include"]] if a.get("include") else [])], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout
            return "\n".join(line[:240] for line in out.splitlines()[:60]) or "no matches"
        if name == "todowrite":
            return "The list is saved."
        return f"The tool {name} is not available in this session. Use read, grep and glob."
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


class Client:
    def __init__(self, port):
        self.port = port

    def post(self, path, body, timeout=1200):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=timeout))

    def leave(self, path, body, after):
        """Streams until the first piece of the answer has come, and `after` seconds longer. Returns the reasoning and the text up to there."""
        c, reasoning, text, end = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1200), "", "", None
        c.request("POST", path, json.dumps({**body, "stream": True, "verbose": False, "return_tokens": False}), {"Content-Type": "application/json"})
        answer = c.getresponse()
        while end is None or time.time() < end:
            line = answer.readline()
            if not line or b"[DONE]" in line:
                break
            if line.startswith(b"data: "):
                delta = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta", {})
                reasoning += delta.get("reasoning_content") or ""
                text += delta.get("content") or ""
                if end is None and (reasoning or text):
                    end = time.time() + after
        c.close()
        return reasoning, text


def session(client, opts, index, name, n_tokens, drop):
    rng = random.Random(f"{opts.seed}{name}")
    files = sorted(p for pattern in ("src/*.cpp", "common/*.cpp", "tools/server/*.cpp", "ggml/src/*.c*", "ggml/src/ggml-cpu/*.cpp", "src/models/*.cpp") for p in ROOT.glob(pattern))
    rng.shuffle(files)
    ids = []
    while len(ids) < n_tokens:
        p = files.pop()
        ids += client.post("/tokenize", {"content": f"\n// file: {p.relative_to(ROOT)}\n{p.read_text(errors='replace')}"})["tokens"]
    text = client.post("/detokenize", {"tokens": ids[:n_tokens]})["content"] if n_tokens else ""
    messages = [{"role": "system", "content": f"You are a coding agent in the terminal. The project is in {ROOT}. Use the tools to read files before you answer. This is session {name}."},
                {"role": "user", "content": (f"{text}\n\nThese are files of the project.\n\n" if text else "") + TASKS[index % len(TASKS)]}]
    rows, n_more = [], 0
    for turn in range(opts.turns):
        body = {"messages": messages, "tools": AGENT["tools"], "tool_choice": "auto", "max_tokens": opts.max_tokens, "seed": rng.randrange(1 << 31), "cache_prompt": True,
                "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": True}, "verbose": True, "return_tokens": True}
        if turn > 0 and rng.random() < opts.cancel:
            reasoning, text = client.leave("/v1/chat/completions", body, rng.uniform(0.05, 6))
            if reasoning or text:
                messages.append({"role": "assistant", "content": text} | ({} if drop else {"reasoning_content": reasoning}))
            messages.append({"role": "user", "content": MORE[n_more % len(MORE)]})
            n_more += 1
            print(f"{name} turn {turn}: left after {len(reasoning) + len(text)} characters", flush=True)
            continue
        answer = client.post("/v1/chat/completions", body)
        message, v, t = answer["choices"][0]["message"], answer["__verbose"], answer["timings"]
        rows.append({"turn": turn, "prompt": v["prompt"], "n_prompt": v["tokens_evaluated"], "tokens": v["tokens"], "timings": t})
        accepted = t.get("draft_n_accepted", 0)
        print(f"{name} turn {turn}: context {t.get('cache_n', 0) + t['prompt_n'] + t['predicted_n']}, {t['prompt_n']} read, {t['predicted_n']} generated, {t['predicted_per_second']:.0f} tok/s, "
              f"{t['predicted_ms'] / max(1, t['predicted_n'] - accepted):.2f} ms per round, {answer['choices'][0]['finish_reason']}", flush=True)
        messages.append({k: message[k] for k in ("role", "reasoning_content", "tool_calls") if message.get(k) and not (drop and k == "reasoning_content")} | {"content": message.get("content") or ""})
        for call in message.get("tool_calls") or []:
            try:
                arguments = json.loads(call["function"]["arguments"])
            except ValueError:
                arguments = {}
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": run_tool(call["function"]["name"], arguments)})
        if not message.get("tool_calls"):
            messages.append({"role": "user", "content": MORE[n_more % len(MORE)]})
            n_more += 1
    return name, rows


def conversations(client, name, rows):
    """The last prompt holds the answers before it, so one pass over it can judge all of them. The other ones get a conversation of their own."""
    sequences = []
    for row in rows:
        prompt = client.post("/tokenize", {"content": row["prompt"], "add_special": False, "parse_special": True})["tokens"]
        assert len(prompt) == row["n_prompt"], (name, row["turn"], len(prompt), row["n_prompt"])
        sequences.append((row["turn"], prompt, row["tokens"]))
    out = []
    while sequences:
        _, prompt, generated = sequences[-1]
        full, ranges, rest = prompt + generated, [], []
        for turn, p, g in sequences:
            if full[:len(p) + len(g)] == p + g:
                ranges.append([len(p), len(p) + len(g)])
            else:
                rest.append((turn, p, g))
        out.append({"key": f"{name}.{len(out)}", "tokens": full, "generated": ranges})
        sequences = rest
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bin"); parser.add_argument("out")
    parser.add_argument("--sessions", nargs="+", default=["a:0", "b:20000"])
    parser.add_argument("--turns", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--cancel", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--port", type=int, default=18940)
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("-d", "--draft", required=True)
    parser.add_argument("server_args", nargs="*")
    opts = parser.parse_args()
    args = [f"{opts.bin}/llama-server", "-m", opts.model, "-md", opts.draft, *ARGS, "--host", "127.0.0.1", "--port", str(opts.port), *opts.server_args]
    env = {**os.environ, **ENV, "LD_LIBRARY_PATH": opts.bin + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    client = Client(opts.port)
    with open(opts.out + ".log", "w") as log:
        server = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{opts.port}/health", timeout=2)
                    break
                except OSError:
                    if server.poll() is not None:
                        sys.exit("the server has ended")
                    time.sleep(0.5)
            plan = [(i, s.split(":")[0], int(s.split(":")[1]), s.endswith(":drop")) for i, s in enumerate(opts.sessions)]
            with concurrent.futures.ThreadPoolExecutor(len(plan)) as pool:
                done = list(pool.map(lambda p: session(client, opts, *p), plan))
            with open(opts.out, "w") as f:
                for name, rows in done:
                    for c in conversations(client, name, rows):
                        f.write(json.dumps(c) + "\n")
                        print(f"{c['key']}: {len(c['tokens'])} tokens, {len(c['generated'])} answers with {sum(b - a for a, b in c['generated'])} tokens to judge")
        finally:
            server.send_signal(signal.SIGINT)
            try:
                server.wait(60)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
