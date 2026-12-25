"""rescore_report.py FILE.judged.jsonl [N_WORST]: do the generated tokens follow the distribution of the model?"""
import json, math, sys

rows = []
for line in open(sys.argv[1]):
    c = json.loads(line)
    in_call = False
    pieces = {}
    for place, token, piece, rank, p, q, entropy, variance, before, *best in c["judged"]:
        if piece == "<tool_call>":
            in_call = True
        rows.append(dict(key=c["key"], place=place, token=token, piece=piece, rank=rank, p=p, q=q, h=entropy, v=variance, before=before, call=in_call))
        if piece in ("</tool_call>", "<|im_end|>"):
            in_call = False

def line(name, some):
    if not some:
        return
    inside = [r for r in some if r["q"] > 0]
    z = sum(-math.log(r["q"]) - r["h"] for r in inside) / math.sqrt(max(1e-9, sum(r["v"] for r in inside)))
    extra = sum(-math.log(r["q"]) - r["h"] for r in inside) / len(inside)
    out = [r for r in some if r["q"] == 0]
    # how far behind the limit: rank 20 and more, or the share of the better tokens above 0.95
    print(f"{name:26s} {len(some):6d} tokens | best token {100 * sum(r['rank'] == 0 for r in some) / len(some):5.1f}% | surprise - expected {extra:+.4f} (z {z:+.1f}) | "
          f"outside {len(out):3d}: rank >= 20 {sum(r['rank'] >= 20 for r in out):2d}, rank >= 40 {sum(r['rank'] >= 40 for r in out):2d}, p < 0.001 {sum(r['p'] < 1e-3 for r in out):2d}, p < 0.0001 {sum(r['p'] < 1e-4 for r in out):2d}")

line("all", rows)
line("reasoning and text", [r for r in rows if not r["call"]])
line("tool calls", [r for r in rows if r["call"]])
for first, last in ((0, 10), (10, 30), (30, 60), (60, 120), (120, 200), (200, 300), (300, 420)):
    line(f"context {first}k to {last}k", [r for r in rows if first * 1000 <= r["place"] < last * 1000])
for key in sorted({r["key"] for r in rows}):
    line(key, [r for r in rows if r["key"] == key])
print("least probable tokens:")
index = {(r["key"], r["place"]): r for r in rows}
for r in sorted(rows, key=lambda r: r["p"])[:int(sys.argv[2]) if len(sys.argv) > 2 else 12]:
    text = "".join(index.get((r["key"], r["place"] + d), {"piece": ""})["piece"] for d in range(-14, 0))
    after = "".join(index.get((r["key"], r["place"] + d), {"piece": ""})["piece"] for d in range(1, 8))
    print(f"  {r['key']} {r['place']}: p {r['p']:.2e} rank {r['rank']} better ones {r['before']:.3f} | {text!r} >>{r['piece']!r}<< {after!r}")
