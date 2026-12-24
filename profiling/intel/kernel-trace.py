#!/usr/bin/env python3
"""Summarize a timeline of kernel-trace.so per round of speculative decoding.

  kernel-trace.py out.tsv --marker q_id_glu --per-round 40 [--from 0.6] [--top 40]

The marker is a kernel that runs a fixed number of times in each round, here the expert kernel of the 40 layers.
Only the rounds at the end count (--from, as a part of the markers), so the model load and the prompt stay out.
"""

import argparse
import collections
import re


def short(name):
    """The part of a SYCL kernel name that tells the kernels apart."""
    name = re.sub(r"typeinfo name for |\(anonymous namespace\)::|sycl::_V1::|ext::oneapi::|detail::half_impl::|ggml_sycl::|const&?", "", name)
    name = re.sub(r"\((?:[^()]|\([^()]*\))*\)(?=::|$| )", "", name)
    return re.sub(r"\{lambda[^}]*\}(#\d+)?|::operator\(\)|\s+", " ", name).strip(" :")


def load(path):
    """The commands in the order of their start. The tracer gives a few commands an impossible end: leave them out."""
    rows = []
    with open(path) as file:
        for line in file:
            start, end, name = line.rstrip("\n").split("\t", 2)
            if 0 <= int(end) - int(start) < 1e9:
                rows.append((int(start), int(end), name))
    return sorted(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace")
    parser.add_argument("--marker", required=True, help="regular expression of the marker kernel")
    parser.add_argument("--per-round", type=int, required=True, help="launches of the marker in one round")
    parser.add_argument("--from", type=float, default=0.6, dest="start_part")
    parser.add_argument("--top", type=int, default=40)
    opts = parser.parse_args()

    rows = load(opts.trace)
    marks = [i for i, row in enumerate(rows) if re.search(opts.marker, row[2])]
    marks = marks[int(len(marks) * opts.start_part):]
    rounds = (len(marks) - 1) // opts.per_round
    if rounds < 1:
        parser.error(f"only {len(marks)} launches match the marker in the last part of the timeline")
    rows = rows[marks[0]:marks[rounds * opts.per_round]]  # whole rounds, from marker to marker

    busy, end = 0, rows[0][0]
    work = collections.defaultdict(lambda: [0, 0, 0])  # launches, ns on the GPU, ns idle just before
    gaps = collections.Counter()
    for start, stop, name in rows:
        idle = max(0, start - end)
        busy += max(0, stop - max(start, end))
        end = max(end, stop)
        entry = work[short(name)]
        entry[0] += 1
        entry[1] += stop - start
        entry[2] += idle
        gaps["> 100 us" if idle > 1e5 else "10-100 us" if idle > 1e4 else "1-10 us" if idle > 1e3 else "< 1 us"] += idle

    span = end - rows[0][0]
    ms = lambda ns: ns / rounds / 1e6
    print(f"{rounds} rounds, per round: span {ms(span):.3f} ms, GPU busy {ms(busy):.3f} ms, idle {ms(span - busy):.3f} ms, "
          f"{len(rows) / rounds:.0f} commands")
    print("idle by gap length: " + ", ".join(f"{k} {ms(v):.3f} ms" for k, v in gaps.most_common()))
    print(f"\n{'launches':>9}{'ms':>8}{'%':>6}{'us each':>9}{'idle before':>13}  kernel")
    for name, (launches, spent, idle) in sorted(work.items(), key=lambda item: -item[1][1])[:opts.top]:
        print(f"{launches / rounds:>9.1f}{ms(spent):>8.3f}{100 * spent / busy:>6.1f}{spent / launches / 1e3:>9.2f}{ms(idle):>13.3f}  {name[:150]}")


if __name__ == "__main__":
    main()
