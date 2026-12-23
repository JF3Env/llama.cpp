#!/usr/bin/env python3
"""Summarize `unitrace -d` logs: device time per kernel, next to its spill and private memory.

Usage: trace-summary.py [-m] [-t TOKENS] LOG [NEW_LOG]
  -m         only the kernels that keep registers or private arrays in memory
  -t TOKENS  only the kernels that run for every token of a decode run of TOKENS tokens (the warmup token included),
             with the launches and the time per token
  NEW_LOG    also print the average time in a second log and the speedup
"""
import argparse
import re


def short(name):
    name = re.sub(r"typeinfo name for |sycl::_V1::(detail::half_impl::|ext::oneapi::)?", "", name.strip().strip('"'))
    launched = re.search(r"&(?:void )?(\w+<[^>]*>)\(", name)
    return launched.group(1) if launched else re.sub(r"\(.*|^void ", "", name)


def read(path):
    kernels = {}
    section = None
    for line in open(path, errors="replace"):
        if "=== " in line:
            section = None
        header = line.strip()
        if header.startswith("Kernel,") and "Calls," in header:
            section = "time"
        elif header.startswith("Kernel,") and "Private Memory" in header:
            section = "memory"
        elif section and line.strip():
            # the kernel name can hold commas, the numbers at the end cannot
            cells = [cell.strip() for cell in line.rsplit(",", 6 if section == "time" else 7)]
            if section == "time" and len(cells) == 7 and cells[1].isdigit():
                entry = kernels.setdefault(short(cells[0]), [0, 0, 0, 0])
                entry[0] += int(cells[1])
                entry[1] += int(cells[2])
            elif section == "memory" and len(cells) == 8 and cells[5].isdigit():
                entry = kernels.setdefault(short(cells[0]), [0, 0, 0, 0])
                entry[2] = max(entry[2], int(cells[5]))
                entry[3] = max(entry[3], int(cells[6]))
    return kernels


def per_token(kernels, tokens):
    return {name: entry for name, entry in kernels.items() if entry[0] and entry[0] % tokens == 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", dest="only_memory", action="store_true")
    parser.add_argument("-t", dest="tokens", type=int, default=1)
    parser.add_argument("logs", nargs="+")
    args = parser.parse_args()
    only_memory, tokens = args.only_memory, args.tokens

    logs = [per_token(read(path), tokens) for path in args.logs]
    total = sum(entry[1] for entry in logs[0].values())
    print(f"{'calls':>7} {'avg us':>9} {'share':>6} {'private':>8} {'spill':>6}  kernel" + ("  (new avg us, speedup)" if len(logs) > 1 else ""))
    for name, (calls, time, private, spill) in sorted(logs[0].items(), key=lambda item: -item[1][1]):
        if not calls or (only_memory and not private and not spill):
            continue
        line = f"{calls // tokens:7} {time / calls / 1e3:9.2f} {100 * time / total:5.1f}% {private:8} {spill:6}  {name[:110]}"
        if len(logs) > 1 and logs[1].get(name, [0])[0]:
            new_calls, new_time, new_private, new_spill = logs[1][name]
            new = new_time / new_calls
            line += f"  ({new / 1e3:.2f}, {time / calls / new:.2f}x, private {new_private}, spill {new_spill})"
        print(line)
    for log in logs:
        calls, time = (sum(entry[i] for entry in log.values()) for i in (0, 1))
        unit = "per token" if tokens > 1 else "in total"
        print(f"{calls // tokens} launches and {time / tokens / 1e6:.3f} ms of device time {unit}")


main()
