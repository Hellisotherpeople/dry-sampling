"""Parse llama.cpp perf logs written by bench/latency.sh into one JSON file.

    python bench/parse_latency.py results/latency results/side/latency.json
"""
import glob
import json
import os
import re
import statistics as st
import sys

src, dst = sys.argv[1], sys.argv[2]
rows = {}
for p in sorted(glob.glob(os.path.join(src, "*.log"))):
    tag, ctx, prompt, rep = os.path.basename(p)[:-4].split("__")
    txt = open(p, errors="ignore").read()
    # llama.cpp prints the total sampler time and the per-run decode time:
    #   sampling time = 207.31 ms
    #   eval time = 2133.58 ms / 255 runs
    ms = re.search(r"sampling time\s*=\s*([\d.]+)\s*ms", txt)
    me = re.search(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs", txt)
    if not (ms and me):
        continue
    n = int(me.group(2)) + 1                 # tokens sampled = decode runs + the first token
    key = (tag, int(ctx[3:]), prompt.split("_")[0])
    rows.setdefault(key, []).append((float(ms.group(1)) / n, float(me.group(1)) / int(me.group(2))))
out = []
for (tag, ctx, kind), v in sorted(rows.items()):
    out.append({"tag": tag, "ctx": ctx, "kind": kind, "n": len(v),
                "sample_ms": st.mean(x[0] for x in v), "eval_ms": st.mean(x[1] for x in v),
                "sample_sd": st.pstdev(x[0] for x in v)})
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
json.dump(out, open(dst, "w"), indent=1)
for r in out:
    print(f"{r['tag']:<10} ctx={r['ctx']:<7} {r['kind']:<5} sampling {r['sample_ms']:.4f} ms/tok  "
          f"forward {r['eval_ms']:.3f} ms/tok  (n={r['n']})")
