#!/usr/bin/env python3
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO = os.getcwd()
SCRATCH = os.environ.get("SCRATCH", tempfile.gettempdir())
MODEL_DIR = "/ai/models/llm/Qwen4-35B-A3B"
M_IQ4 = f"{MODEL_DIR}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
M_Q4K = f"{MODEL_DIR}/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
D_Q8 = f"{MODEL_DIR}/dflash-Qwen4-35B-A3B-Q8_0-attn.gguf"
D_Q4 = f"{MODEL_DIR}/dflash-Qwen4-35B-A3B-Q4_K_M-attn.gguf"

GSM8K_MSG = (
    "Solve step by step and give the final integer answer: "
    "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. "
    "She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?"
)

CODE_MSG = (
    "Write a complete, clean C++20 thread-safe LRU cache with O(1) get and put, supporting max capacity, "
    "eviction callback, and a small self-test in main(). Output only valid C++ code."
)


def post_chat(url, messages, max_tokens=256, enable_thinking=True):
    payload = {
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


def precheck_exclusivity(label):
    lsof_out = subprocess.run(
        ["bash", "-c", "lsof /dev/dri/card0 /dev/dri/renderD129 2>/dev/null || true"],
        capture_output=True, text=True
    ).stdout.strip()
    freq_out = subprocess.run(
        ["bash", "-c", "cat /sys/class/drm/card*/gt/gt0/rps_act_freq_mhz /sys/class/drm/card*/device/tile0/gt0/freq0/act_freq 2>/dev/null | tr '\n' ' ' || true"],
        capture_output=True, text=True
    ).stdout.strip()
    up_out = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    gpu_busy = [ln for ln in lsof_out.splitlines() if ln.strip() and not ln.startswith("COMMAND")]
    print(f"[{label}] PRECHECK gpu_procs={len(gpu_busy)} act_freq=[{freq_out}] | {up_out}")
    if gpu_busy:
        raise RuntimeError(f"GPU NOT EXCLUSIVE before {label}:\n" + "\n".join(gpu_busy))


def run_case(label, model_path, draft_path, pmin, graph_enable, spec_type="draft-dflash2", extra_args=None, extra_env=None, port=18920, ctx=409600):
    precheck_exclusivity(label)
    os.makedirs(f"{SCRATCH}/tmp", exist_ok=True)
    with tempfile.TemporaryDirectory(dir=f"{SCRATCH}/tmp", prefix="sbench_") as tdir:
        log_path = os.path.join(tdir, "srv.log")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{REPO}/build-sycl-bmg/bin:" + env.get("LD_LIBRARY_PATH", "")
        env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:0"
        env["SYCL_CACHE_PERSISTENT"] = "1"
        env["SYCL_UR_USE_LEVEL_ZERO_V2"] = "0"
        env["GGML_SYCL_ENABLE_GRAPH"] = str(graph_enable)
        env["GGML_SYCL_MMID_SCHED"] = "1"
        env["GGML_SYCL_MMID_ESIMD"] = "1"
        env["GGML_SYCL_ENABLE_ESIMD"] = "1"
        env["GGML_SYCL_MMVQ_WIDE"] = "1"
        env["GGML_SYCL_ENABLE_XMX_ESIMD"] = "1"
        env["GGML_SYCL_ENABLE_FUSION"] = "1"
        env["GGML_SYCL_FUSE_CONV_WINDOW"] = "1"
        env["GGML_SYCL_FA_DPAS"] = "1"
        env["GGML_SYCL_LIGHTNING_INDEXER"] = "1"
        env["GGML_SYCL_SPARSE_FA"] = "1"
        env["GGML_SYCL_USE_LEVEL_ZERO_API"] = "1"
        env["GGML_SYCL_ENABLE_VMM"] = "1"
        env["GGML_SYCL_ENABLE_HOST_PINNED_MEM"] = "1"
        if extra_env:
            env.update(extra_env)

        cmd = [
            f"{REPO}/build-sycl-bmg/bin/llama-server",
            "-m", model_path,
            "-c", str(ctx),
            "-ub", "512",
            "-b", "512",
            "-np", "1",
            "-t", "10",
            "-ngl", "99",
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--host", "127.0.0.1",
            "--port", str(port),
            "-lv", "3",
        ]
        if spec_type != "none":
            cmd += [
                "-md", draft_path,
                "-ngld", "99",
                "--spec-type", spec_type,
                "--spec-draft-n-max", "7",
                "--spec-draft-p-min", str(pmin),
                "--spec-draft-vocab", "32768",
            ]
        if extra_args:
            cmd += extra_args

        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            try:
                url = f"http://127.0.0.1:{port}"
                for _ in range(180):
                    if proc.poll() is not None:
                        raise RuntimeError(f"{label}: server exited early ({proc.returncode})\n" + open(log_path).read()[-1200:])
                    try:
                        with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError(f"{label}: health timeout")

                # Warmup (excluded)
                post_chat(url, [{"role": "user", "content": "Say hello."}], max_tokens=16, enable_thinking=False)
                # Timed cases
                r_gsm = post_chat(url, [{"role": "user", "content": GSM8K_MSG}], max_tokens=256, enable_thinking=True)
                r_code = post_chat(url, [{"role": "user", "content": CODE_MSG}], max_tokens=256, enable_thinking=False)
            finally:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        log_txt = open(log_path).read()
        reused = re.findall(r"graphs reused\s*=\s*(\d+)", log_txt)
        acc = re.findall(r"draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+)\s*accepted\s*/\s*(\d+)\s*generated\),\s*mean len\s*=\s*([\d.]+)", log_txt)

        def stats(resp, idx):
            t = resp["timings"]
            tok_s = t["predicted_per_second"]
            n_tok = t["predicted_n"]
            ms = t["predicted_ms"]
            g = reused[idx] if idx < len(reused) else "?"
            a = acc[idx] if idx < len(acc) else ("?", "?", "?", "?")
            return tok_s, n_tok, ms, g, a

        gsm = stats(r_gsm, 1)
        code = stats(r_code, 2)
        print(f"[{label}] GSM8K(think=on): {gsm[0]:6.2f} tok/s ({gsm[1]} tok, {gsm[2]:.1f} ms) | acc={gsm[4][0]} mean_len={gsm[4][3]} graphs={gsm[3]}")
        print(f"[{label}] CODE(think=off): {code[0]:6.2f} tok/s ({code[1]} tok, {code[2]:.1f} ms) | acc={code[4][0]} mean_len={code[4][3]} graphs={code[3]}")
        sys.stdout.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["step2", "single"], default="step2")
    ap.add_argument("--label", default="cur")
    ap.add_argument("--model", choices=["iq4", "q4kxl"], default="iq4")
    ap.add_argument("--draft", choices=["q8", "q4km"], default="q8")
    ap.add_argument("--pmin", type=float, default=0.0)
    ap.add_argument("--graph", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=409600)
    ap.add_argument("--spec-type", default="draft-dflash2")
    ap.add_argument("--ot-emb", action="store_true")
    args = ap.parse_args()

    m = M_IQ4 if args.model == "iq4" else M_Q4K
    d = D_Q8 if args.draft == "q8" else D_Q4
    extra = ["-ot", "token_embd.weight=SYCL0"] if args.ot_emb else []
    if args.mode == "step2":
        for g in [0, 1]:
            for pm in [0.0, 0.45]:
                run_case(f"graph={g}_pmin={pm}", m, d, pm, g, spec_type=args.spec_type, extra_args=extra, ctx=args.ctx)
    else:
        run_case(args.label, m, d, args.pmin, args.graph, spec_type=args.spec_type, extra_args=extra, ctx=args.ctx)
