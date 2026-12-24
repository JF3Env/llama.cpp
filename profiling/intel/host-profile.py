#!/usr/bin/env python3
"""Show the samples of host-profile.so as a call tree, in us per round of speculative decoding.

  host-profile.py out.txt [--from 0.5] [--min 20] [--depth 40] [--find REGEX] [--other out2.txt]

A round is one call of llama_process by the context that has the most different batch sizes, the target.
--from leaves out the first rounds, as a part of all.
--find lists the functions that match, each with the time of its calls and all that they call.
--other lists the functions with the largest difference to a second profile.
"""

import argparse
import bisect
import collections
import re
import subprocess


class Module:
    """The functions of a library, from its symbol tables."""

    def __init__(self, path):
        self.name  = path.rsplit("/", 1)[-1]
        self.start = []
        self.names = []
        symbols    = {}
        for table in ("-D", "-a"):
            text = subprocess.run(["nm", table, "-C", "--defined-only", path], capture_output=True, text=True, check=False).stdout
            for line in text.splitlines():
                parts = line.split(" ", 2)
                if len(parts) == 3 and parts[1] in "tTwWiu":
                    symbols[int(parts[0], 16)] = parts[2]
        for address in sorted(symbols):
            self.start.append(address)
            self.names.append(symbols[address])

    def function(self, offset):
        i = bisect.bisect_right(self.start, offset) - 1
        return self.names[i] if i >= 0 else self.name


class Node:
    """A function in the call tree with the number of samples in it."""

    def __init__(self):
        self.n        = 0
        self.children = collections.defaultdict(Node)


def short(name):
    """A C++ name without its arguments."""
    name = re.sub(r"\(anonymous namespace\)::|sycl::_V1::|std::__cxx11::|\[abi:\w+\]", "", name)
    out, depth = [], 0
    for c in name:
        depth += c in "(<"
        if depth == 0:
            out.append(c)
        depth -= c in ")>"
    return "".join(out).replace(" const", "")[:110] or name[:110]


class Profile:
    """The call tree and the time of each function, in us per round."""

    modules = {}
    names   = {}

    def name_of(self, frame):
        if frame not in self.names:
            path, offset = frame.rsplit("+", 1)
            if path not in self.modules:
                self.modules[path] = Module(path)
            # a return address is behind its call
            function = short(self.modules[path].function(int(offset, 16) - 1))
            self.names[frame] = f"{function}  [{self.modules[path].name.split('.so')[0]}]"
        return self.names[frame]

    def __init__(self, path, start):
        decodes   = collections.defaultdict(dict)
        interval  = 0
        self.root = Node()
        count     = collections.Counter()
        with open(path) as file:
            for line in file:
                parts = line.split()
                if parts[0] == "interval":
                    interval = int(parts[1]) / 1e3
                elif parts[0] == "decodes":
                    decodes[parts[1]][int(parts[2])] = int(parts[3])
                elif int(parts[0]) > start * sum(sum(n.values()) for n in decodes.values()):
                    node    = self.root
                    node.n += 1
                    seen    = set()
                    for frame in reversed(parts[2:]):
                        name = self.name_of(frame)
                        node = node.children[name]
                        node.n += 1
                        seen.add(name)
                    count.update(seen)
        self.batches = max(decodes.values(), key=len)
        self.rounds  = (1 - start) * sum(self.batches.values())
        self.scale   = interval / self.rounds
        self.total   = {name: n * self.scale for name, n in count.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile")
    parser.add_argument("--from", type=float, default=0.5, dest="start_part")
    parser.add_argument("--min", type=float, default=20.0, help="us per round, smaller nodes are left out")
    parser.add_argument("--depth", type=int, default=40)
    parser.add_argument("--find")
    parser.add_argument("--other")
    opts = parser.parse_args()

    profile = Profile(opts.profile, opts.start_part)
    print(f"{profile.rounds:.0f} rounds, {profile.root.n * profile.scale / 1e3:.3f} ms per round; batches of the target: {dict(sorted(profile.batches.items()))}")

    if opts.other:
        other = Profile(opts.other, opts.start_part)
        print(f"{other.rounds:.0f} rounds, {other.root.n * other.scale / 1e3:.3f} ms per round in the other profile")
        change = {name: other.total.get(name, 0) - profile.total.get(name, 0) for name in set(profile.total) | set(other.total)}
        for name in sorted(change, key=lambda name: -abs(change[name])):
            if abs(change[name]) >= opts.min and re.search(opts.find or "", name):
                print(f"{change[name]:+9.1f}  {profile.total.get(name, 0):9.1f} -> {other.total.get(name, 0):9.1f}  {name}")
        return

    if opts.find:
        for name, us in sorted(profile.total.items(), key=lambda item: -item[1]):
            if re.search(opts.find, name):
                print(f"{us:9.1f}  {name}")
        return

    def show(node, depth):
        for name, child in sorted(node.children.items(), key=lambda item: -item[1].n):
            us = child.n * profile.scale
            if us >= opts.min and depth <= opts.depth:
                own = us - sum(c.n for c in child.children.values()) * profile.scale
                print(f"{us:9.1f} {own:8.1f}  {'  ' * depth}{name}")
                show(child, depth + 1)

    print("    total     self")
    show(profile.root, 0)


if __name__ == "__main__":
    main()
