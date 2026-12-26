#!/usr/bin/env python3
"""Compare llama-server variants with speculative decoding on the Arc card, or on an NVIDIA card with --nvidia.

The variants take turns (A B B A ...), each time with a new server, so a slow drift of the machine hits all of them.

  synth   one long generation with synthetic acceptance: every variant does the same rounds, whatever the text.
          The text soon repeats itself, so it reuses the same experts and table rows: good to compare the runtime,
          but its time per round is lower than the real one.
  real    prose, code and math prompts: the speed a user sees. The score is the mean of the three categories.
          Greedy requests repeat to about 1%, so its time per round is the number to use for kernel work.
          With --context N each question stands behind a conversation of N tokens about source files, as in a session of a
          coding agent. The conversation and its state are kept in results/history, so every session starts from the same
          state in seconds. Always name the context of a number: a long one costs time in every round.
          With --tools the requests carry the tools of a coding agent, so the server watches for tool calls, and there is
          a fourth category with tasks that end in tool calls. It does not count in the score.
  fetch   download the prompts of the real mode (SPEED-Bench, evaluation license: keep them out of the repository).
  show    print the report of a result file again: spec_bench.py show results/spec/X.json

A variant is a name, then bin=<build>/bin, environment variables, and server arguments after "--". It can take another
drafter with draft=<file>, or none with draft=none, and stay on some cores with cpus=0-11:

  spec_bench.py synth -m M.gguf -d D.gguf --variant 'old bin=/a/bin' --variant 'new bin=/b/bin GGML_X=1 -- -ub 256'

The first variant is the reference of the comparison. Source the oneAPI environment first.

The report takes the median of each request over the blocks, so a stall of the machine in one block does not count. The
column "stalls" gives the part of the requests that took 1.3 times their median or more, "busy" the part of the time with
work on the compute engine, and "faults" the page faults of the server that needed the disk or the swap, per round.
"""

import argparse
import contextlib
import ctypes
import hashlib
import itertools
import json
import math
import os
import pathlib
import random
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

PROMPTS = pathlib.Path.home() / ".cache/llama-bench/speed-bench/qualitative.json"
RESULTS = pathlib.Path(__file__).resolve().parent / "results" / "spec"
HISTORY = RESULTS.parent / "history"
AGENT = pathlib.Path(__file__).with_name("coding_agent.json")
SOURCES = "src/**/*.cpp", "common/**/*.cpp", "tools/**/*.cpp", "ggml/src/**/*.c*", "docs/**/*.md"
CATEGORIES = {"prose": "writing", "code": "coding", "math": "math"}

SERVER_ARGS = shlex.split("-c 409600 -b 512 -ub 512 -np 1 -t 10 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -lzm off --jinja -lv 3")
DRAFT_ARGS = shlex.split("-ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 7")
DRAFT_VOCAB_ARGS = ["--spec-draft-vocab", "32768"]  # not in upstream

SERVER_ENV = {
    "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
    "SYCL_CACHE_PERSISTENT": "1",
    "GGML_SYCL_ENABLE_GRAPH": "1",
}


class Variant:
    def __init__(self, text):
        words = shlex.split(text)
        split = words.index("--") if "--" in words else len(words)
        settings = dict(word.split("=", 1) for word in words[1:split])
        self.name = words[0]
        self.bin = pathlib.Path(settings.pop("bin")).resolve()
        self.cpus = settings.pop("cpus", None)
        self.draft = settings.pop("draft", None)
        self.env = settings
        self.args = words[split + 1:]

    def fingerprint(self):
        libs = ["libggml-sycl.so", "libggml-cuda.so", "libllama.so", "libllama-common.so", "libllama-server-impl.so"]
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        return {lib: digest(self.bin / lib) for lib in libs if (self.bin / lib).exists()}


class Card:
    """The sysfs files of the card that the xe driver runs."""

    def __init__(self):
        for card in pathlib.Path("/sys/class/drm").glob("card[0-9]"):
            if (card / "device/driver").resolve().name == "xe":
                self.device = card / "device"
                break
        else:
            sys.exit("no card with the xe driver")
        self.freq = self.device / "tile0/gt0/freq0/act_freq"
        self.hwmon = next((self.device / "hwmon").iterdir())
        self.nodes = [f"/dev/dri/{node.name}" for node in (self.device / "drm").iterdir() if node.name != "version"]

    def users(self):
        """The display server opens every card, also one without a monitor."""
        pids = subprocess.run(["fuser", *self.nodes], capture_output=True, text=True).stdout.split()
        return [pid for pid in pids if pathlib.Path(f"/proc/{pid}/comm").read_text().strip() != "Xorg"]

    def energy_j(self):
        return int((self.hwmon / "energy1_input").read_text()) / 1e6

    def mhz(self):
        return int(self.freq.read_text())

    def engine_cycles(self, pid):
        """Cycles that the server used the compute engine of the card, and all the cycles of that clock."""
        fdinfo = next(f for f in pathlib.Path(f"/proc/{pid}/fdinfo").iterdir() if "drm-driver:\txe" in f.read_text())
        fields = dict(line.split(":", 1) for line in fdinfo.read_text().splitlines())
        return int(fields["drm-cycles-ccs"]), int(fields["drm-total-cycles-ccs"])

    def vram_temp_c(self):
        return max(int((self.hwmon / f"temp{i}_input").read_text()) for i in range(6, 22)) / 1000


class NvidiaCard:
    """The same values from the management library of the first NVIDIA card. The temperature is the one of the GPU."""

    def __init__(self):
        self.nvml, self.device, self.used, self.total = ctypes.CDLL("libnvidia-ml.so.1"), ctypes.c_void_p(), 0, 0
        if self.nvml.nvmlInit_v2() or self.nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.device)):
            sys.exit("no NVIDIA card")

    def read(self, function, *args, kind=ctypes.c_uint):
        value = kind()
        if error := getattr(self.nvml, function)(self.device, *args, ctypes.byref(value)):
            sys.exit(f"{function}: error {error}")
        return value

    def users(self):
        command = ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.split()

    def energy_j(self):
        return self.read("nvmlDeviceGetTotalEnergyConsumption", kind=ctypes.c_ulonglong).value / 1e3

    def mhz(self):
        self.used += self.read("nvmlDeviceGetUtilizationRates", kind=ctypes.c_uint * 2)[0]
        self.total += 100
        return self.read("nvmlDeviceGetClockInfo", 1).value

    def engine_cycles(self, _):
        """The driver gives only a percentage, so this is the sum of the samples that mhz() takes."""
        return self.used, self.total

    def vram_temp_c(self):
        return self.read("nvmlDeviceGetTemperature", 0).value


class Probe:
    """What the machine did during one request: clock, power and load of the GPU, CPU cores of other processes, faults."""

    def __init__(self, card, pid):
        self.card, self.pid = card, pid

    def cpu_ticks(self):
        total = [int(x) for x in pathlib.Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
        return sum(total) - total[3] - total[4], int(self.server_stat()[11]) + int(self.server_stat()[12])

    def server_stat(self):
        return pathlib.Path(f"/proc/{self.pid}/stat").read_text().rsplit(")", 1)[1].split()

    def major_faults(self):
        return int(self.server_stat()[9])

    def sample(self):
        while not self.done.wait(0.05):
            self.clocks.append(self.card.mhz())

    def __enter__(self):
        self.clocks, self.done = [], threading.Event()
        self.thread = threading.Thread(target=self.sample)
        self.busy, self.server = self.cpu_ticks()
        self.faults = self.major_faults()
        self.cycles = self.card.engine_cycles(self.pid)
        self.energy, self.start = self.card.energy_j(), time.monotonic()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        seconds = time.monotonic() - self.start
        busy, server = self.cpu_ticks()
        ticks = os.sysconf("SC_CLK_TCK") * seconds
        used, cycles = (now - then for now, then in zip(self.card.engine_cycles(self.pid), self.cycles))
        self.result = {
            "gpu_busy": used / max(1, cycles),
            "mhz": statistics.fmean(self.clocks) if self.clocks else 0.0,
            "watts": (self.card.energy_j() - self.energy) / seconds,
            "server_cores": (server - self.server) / ticks,
            "other_cores": max(0.0, (busy - self.busy - (server - self.server)) / ticks),
            "faults": self.major_faults() - self.faults,
        }


def ancestors():
    """This process and its parents: their command lines can hold the pattern of the processes to pause."""
    pids, pid = [], str(os.getpid())
    while pid != "0":
        pids.append(pid)
        pid = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1]
    return pids


@contextlib.contextmanager
def paused(pattern):
    """Stop the matching processes. A guard resumes them even if this script is killed."""
    pids = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split() if pattern else []
    pids = [pid for pid in pids if pid not in ancestors()]
    if not pids:
        yield
        return
    resume = f"kill -CONT {' '.join(pids)} 2>/dev/null"
    guard = subprocess.Popen(["sh", "-c", f"while kill -0 {os.getpid()} 2>/dev/null; do sleep 1; done; {resume}"],
                             start_new_session=True)
    subprocess.run(["kill", "-STOP", *pids], stderr=subprocess.DEVNULL)
    try:
        yield
    finally:
        subprocess.run(["sh", "-c", resume])
        guard.kill()
        guard.wait()


def server_env(variant):
    env = os.environ | SERVER_ENV | variant.env
    env["LD_LIBRARY_PATH"] = f"{variant.bin}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def server_has(variant, option):
    res = subprocess.run([str(variant.bin / "llama-server"), "--help"], env=server_env(variant), capture_output=True, text=True, check=True)
    return option in res.stdout + res.stderr


@contextlib.contextmanager
def server(variant, opts, card):
    if card.users():
        sys.exit(f"the card is in use by pid {' '.join(card.users())}")
    draft = variant.draft or opts.draft
    spec = [] if draft in (None, "none") else ["-md", draft, *DRAFT_ARGS]
    if spec and server_has(variant, DRAFT_VOCAB_ARGS[0]):
        spec += DRAFT_VOCAB_ARGS
    extra = ["--spec-synth-len", str(opts.accept)] if opts.mode == "synth" else []
    if opts.context:
        HISTORY.mkdir(parents=True, exist_ok=True)
        extra += ["--slot-save-path", str(HISTORY)]
    cmd = [str(variant.bin / "llama-server"), "-m", opts.model, *SERVER_ARGS, *spec, *extra, *variant.args,
           "--host", "127.0.0.1", "--port", str(opts.port)]
    if variant.cpus:
        cmd = ["taskset", "-c", variant.cpus, *cmd]
    env = server_env(variant)
    with tempfile.NamedTemporaryFile("w+", prefix=f"spec-{variant.name}-", suffix=".log", delete=False) as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(opts.timeout):
            if proc.poll() is not None:
                sys.exit(f"{variant.name}: the server stopped, see {log.name}")
            with contextlib.suppress(OSError):
                if urllib.request.urlopen(f"http://127.0.0.1:{opts.port}/health", timeout=2).status == 200:
                    break
            time.sleep(1)
        else:
            sys.exit(f"{variant.name}: no answer from the server, see {log.name}")
        yield proc
        os.unlink(log.name)
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def ask(opts, path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{opts.port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=opts.timeout) as answer:
        return json.load(answer)


def conversation(opts):
    """The turns before each question: source files with opts.context tokens. They are chosen once and then kept."""
    if not opts.context:
        return []
    kept = HISTORY / f"{opts.context}.json"
    if not kept.exists():
        root = pathlib.Path(__file__).resolve().parents[2]
        names = sorted(name for pattern in SOURCES for name in root.glob(pattern))
        random.Random(opts.seed).shuffle(names)
        tokens = []
        while len(tokens) < opts.context:
            name = names.pop()
            text = f"\n// file: {name.relative_to(root)}\n{name.read_text(errors='replace')}"
            tokens += ask(opts, "/tokenize", {"content": text})["tokens"]
        text = ask(opts, "/detokenize", {"tokens": tokens[:opts.context]})["content"]
        kept.write_text(json.dumps([{"role": "user", "content": f"{text}\n\nRead these files. My questions follow."},
                                    {"role": "assistant", "content": "I have read the files."}]))
    return json.loads(kept.read_text())


def enter_conversation(opts, path, body):
    """Load the state of the conversation. If there is none that fits, let the server read it, which takes minutes.

    The chat template writes the thinking mode and the tools at the start of the prompt, so each mode has its own state."""
    thinking = "-thinking" if body["chat_template_kwargs"]["enable_thinking"] else ""
    tools = "-tools" if opts.tools else ""
    state = f"{pathlib.Path(opts.model).stem}-{opts.context}{tools}{thinking}.state"
    kept = (HISTORY / state).exists()
    if kept:
        try:
            return ask(opts, "/slots/0?action=restore", {"filename": state})
        except urllib.error.HTTPError as error:
            print(f"cannot use {state}: {error.read().decode(errors='replace')}", flush=True)
    timings = ask(opts, path, body)["timings"]
    print(f"read {timings['prompt_n']} tokens with {timings['prompt_per_second']:.0f} tok/s", flush=True)
    if not kept:
        ask(opts, "/slots/0?action=save", {"filename": state})


def requests(opts):
    """Yield (key, category, path, body) for the requests of one session."""
    common = {"seed": opts.seed, "cache_prompt": bool(opts.context)}
    if opts.mode == "synth":
        text = "Write a long story about a lighthouse keeper who repairs clocks."
        for i in range(opts.repeat):
            yield f"synth{i}", "synth", "/completion", common | {
                "prompt": text, "n_predict": opts.tokens, "temperature": 0.0}
        return
    rows = json.loads(PROMPTS.read_text())
    before = conversation(opts)
    agent = json.loads(AGENT.read_text()) if opts.tools else {}
    if opts.tools:
        common |= {"tools": agent["tools"], "tool_choice": "auto"}
    common |= {"temperature": 0.0} if opts.greedy else {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    questions = []
    for name, category in CATEGORIES.items():
        # only the first turn is used; some rows hold a placeholder in place of the prompt
        usable = [row for row in rows if row["category"] == category
                  and 15 < len(row["turns"][0]) < 3000 and not row["turns"][0].startswith("FULL BENCHMARK DATA")]
        if len(usable) < opts.skip + opts.prompts:
            sys.exit(f"only {len(usable)} usable prompts in the category {category}")
        questions += [(row["question_id"][:8], name, row["turns"][0])
                      for row in sorted(usable, key=lambda row: row["question_id"])[opts.skip:opts.skip + opts.prompts]]
    questions += [(f"task{i}", "calls", text) for i, text in enumerate(agent.get("tasks", [])[:opts.prompts])]
    for think, (key, name, text) in itertools.product((False, True), questions):
        yield f"{key}{'+think' if think else ''}", name, "/v1/chat/completions", common | {
            "messages": [*before, {"role": "user", "content": text}], "max_tokens": opts.tokens,
            "chat_template_kwargs": {"enable_thinking": think}}


def session(variant, opts, card):
    records = []
    with server(variant, opts, card) as proc:
        mode = None
        for key, category, path, body in requests(opts):
            if mode != (mode := str(body.get("chat_template_kwargs"))):
                if opts.context:
                    enter_conversation(opts, path, body)
                ask(opts, path, body)  # warm-up: graph recording, kernel cache, clocks
            with Probe(card, proc.pid) as probe:
                answer = ask(opts, path, body)
            timings = answer["timings"]
            message = answer["choices"][0]["message"] if "choices" in answer else answer
            text = (message.get("reasoning_content") or "") + (message.get("content") or "")
            text += "".join(call["function"]["arguments"] for call in message.get("tool_calls") or [])
            accepted = timings.get("draft_n_accepted", 0)
            records.append({
                "key": key, "category": category, "tokens": timings["predicted_n"], "ms": timings["predicted_ms"],
                # the first token comes from the prompt, every round adds its accepted tokens and one more
                "rounds": timings["predicted_n"] - 1 - accepted, "accepted": accepted, "drafted": timings.get("draft_n", 0),
                "context": timings.get("cache_n", 0) + timings["prompt_n"] + timings["predicted_n"],
                "text": text, **probe.result})
        vram = card.vram_temp_c()
    return {"variant": variant.name, "vram_c": vram, "requests": records}


def round_ms(records):
    return sum(r["ms"] for r in records) / max(1, sum(r["rounds"] for r in records))


def speed(records):
    """Tokens per second: the mean over prose, code and math, each one as all its tokens over all its time."""
    groups = {}
    for r in records:
        groups.setdefault(r["category"], []).append(r)
    rates = {name: 1000 * sum(r["tokens"] for r in group) / sum(r["ms"] for r in group) for name, group in groups.items()}
    return statistics.fmean(rate for name, rate in rates.items() if name != "calls"), rates


def typical(blocks):
    """One record per request: the one with the median time per round over the blocks."""
    by_key = {}
    for records in blocks:
        for r in records:
            by_key.setdefault(r["key"], []).append(r)
    return {key: sorted(group, key=lambda r: round_ms([r]))[(len(group) - 1) // 2] for key, group in by_key.items()}


def median_interval(values):
    """The median and its 95% confidence interval from the order statistics (sign test)."""
    values, n = sorted(values), len(values)
    k = max((k for k in range(1, n // 2 + 1) if sum(math.comb(n, i) for i in range(k)) / 2 ** n <= 0.025), default=0)
    low, high = (values[k - 1], values[n - k]) if k else (math.nan, math.nan)
    return statistics.median(values), low, high


COLUMNS = {"context": (9, ".0f"), "tok/s": (8, ".1f"), "ms/round": (10, ".3f"), "len": (6, ".2f"), "MHz": (6, ".0f"), "W": (5, ".0f"), "busy": (6, ".0%"),
           "other cores": (13, ".2f"), "faults": (8, ".2f"), "stalls": (8, ".0%")}


def report(names, sessions):
    blocks = {name: [s["requests"] for s in sessions if s["variant"] == name] for name in names}
    runs = {name: typical(records) for name, records in blocks.items() if records}
    print(f"\n{'variant':<16}" + "".join(f"{title:>{width}}" for title, (width, _) in COLUMNS.items()) + "  by category")
    for name, run in runs.items():
        flat = [r for records in blocks[name] for r in records]
        mean = lambda field: statistics.fmean(r.get(field, math.nan) for r in flat)
        tps, rates = speed(run.values())
        rounds = max(1, sum(r["rounds"] for r in run.values()))
        length = sum(r["tokens"] - 1 for r in run.values()) / rounds
        faults = sum(r["faults"] for r in flat) / max(1, sum(r["rounds"] for r in flat))
        stalls = statistics.fmean(round_ms([r]) >= 1.3 * round_ms([run[r["key"]]]) for r in flat)
        row = [mean("context"), tps, round_ms(run.values()), length, mean("mhz"), mean("watts"), mean("gpu_busy"), mean("other_cores"), faults, stalls]
        print(f"{name:<16}" + "".join(f"{value:>{width}{form}}" for value, (width, form) in zip(row, COLUMNS.values()))
              + "  " + "  ".join(f"{k} {v:.1f}" for k, v in rates.items()))
    base = names[0]
    for name in list(runs)[1:]:
        common = [key for key in runs[base] if key in runs[name]]
        ratio, low, high = median_interval([round_ms([runs[name][key]]) / round_ms([runs[base][key]]) for key in common])
        same = sum(runs[base][key]["text"] == runs[name][key]["text"] for key in common)
        gain = speed(runs[name].values())[0] / speed(runs[base].values())[0]
        percent = lambda x: f"{100 * (x - 1):+.1f}%"
        print(f"{name} vs {base}: ms/round {percent(ratio)}  (95% interval {percent(low)} to {percent(high)}), "
              f"tok/s {percent(gain)}, same text in {same} of {len(common)} requests")


def fetch():
    rows, url = [], "https://datasets-server.huggingface.co/rows?"
    while True:
        query = {"dataset": "nvidia/SPEED-Bench", "config": "qualitative", "split": "test", "offset": len(rows), "length": 100}
        page = json.load(urllib.request.urlopen(url + urllib.parse.urlencode(query), timeout=60))
        rows += [row["row"] for row in page["rows"]]
        if len(rows) >= page["num_rows_total"]:
            break
    PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    PROMPTS.write_text(json.dumps(rows))
    print(f"{len(rows)} prompts in {PROMPTS}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["synth", "real", "fetch", "show"])
    parser.add_argument("results", nargs="*", type=pathlib.Path, help="show: result files, their sessions are put together")
    parser.add_argument("-m", "--model")
    parser.add_argument("-d", "--draft")
    parser.add_argument("--variant", action="append", type=Variant, default=[], dest="variants")
    parser.add_argument("--blocks", type=int, default=4, help="sessions per variant")
    parser.add_argument("--repeat", type=int, default=3, help="synth: generations per session")
    parser.add_argument("--accept", type=float, default=5.0, help="synth: mean tokens per round")
    parser.add_argument("--prompts", type=int, default=4, help="real: prompts per category, each one with and without thinking")
    parser.add_argument("--skip", type=int, default=0, help="real: leave out the first prompts, to check on unseen ones")
    parser.add_argument("--context", type=int, default=0, help="real: tokens of the conversation before each question")
    parser.add_argument("--tools", action="store_true", help="real: send the tools of a coding agent, and tasks that use them")
    parser.add_argument("--sampled", action="store_false", dest="greedy", help="real: temperature 1, top-p 0.95, top-k 20")
    parser.add_argument("--tokens", type=int, default=None, help="tokens per generation (synth 1024, real 512)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--pause", default=os.environ.get("BENCH_PAUSE"), help="stop the processes that match this pattern")
    parser.add_argument("--nvidia", action="store_true", help="read clock, power and load of the first NVIDIA card")
    parser.add_argument("--port", type=int, default=18920)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--label", default="run")
    opts = parser.parse_args()
    if opts.mode == "fetch":
        return fetch()
    if opts.mode == "show":
        runs = [json.loads(path.read_text()) for path in opts.results]
        names = dict.fromkeys(v["name"] for run in runs for v in run["variants"])
        return report(list(names), [s for run in runs for s in run["sessions"]])
    if not (opts.model and opts.variants):
        parser.error("this mode needs --model and --variant")
    opts.tokens = opts.tokens or (1024 if opts.mode == "synth" else 512)

    card, sessions = NvidiaCard() if opts.nvidia else Card(), []
    output = RESULTS / f"{time.strftime('%Y%m%d-%H%M%S')}-{re.sub(r'[^A-Za-z0-9_.-]', '_', opts.label)}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if opts.blocks > 1:
        with paused(opts.pause):
            session(opts.variants[0], opts, card)  # the first session after a pause is slower: do not count it
    for block in range(opts.blocks):
        for variant in opts.variants[::-1] if block % 2 else opts.variants:
            with paused(opts.pause):
                sessions.append(session(variant, opts, card))
            records = sessions[-1]["requests"]
            noise = statistics.fmean(r["other_cores"] for r in records)
            print(f"block {block + 1} {variant.name:<16}{opts.context:7d} tokens before {speed(records)[0]:8.2f} tok/s {round_ms(records):8.3f} ms/round  "
                  f"{noise:5.2f} other cores  {sessions[-1]['vram_c']:.0f} C", flush=True)
            output.write_text(json.dumps({
                "options": {k: v for k, v in vars(opts).items() if k != "variants"},
                "variants": [{"name": v.name, "bin": str(v.bin), "cpus": v.cpus, "draft": v.draft, "env": v.env, "args": v.args,
                              "sha256": v.fingerprint()} for v in opts.variants],
                "sessions": sessions}, indent=1))
    report([v.name for v in opts.variants], sessions)
    print(f"\n{output}")


if __name__ == "__main__":
    main()
