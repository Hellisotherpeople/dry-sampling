"""
drybench.run -- generation worker.

    python -m drybench.run --model <path> --plan plan.json --out <dir> [--shard i/n]

A plan is {"units": [unit, ...]}; a unit is

    {"tag": "main", "task": "loop", "task_args": {...}, "regime": "A",
     "seeds": [7, 42, 123], "specs": [<method spec>, ...],
     "families": [...] (optional), "split": "dev" (optional), "max_new": int (optional)}

Output: <out>/<task>__<regime>__<tag>.jsonl[.shardK], one JSON object per
generation, and <out>/prompts__<task>.json with the exact prompt token ids.
The worker is resumable: finished (method, seed, item) triples are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .engine import Engine, make_batches
from .samplers import spec_key
from .tasks import load_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--amateur", default=None)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--tok-budget", type=int, default=400_000)
    ap.add_argument("--max-batch", type=int, default=1024)
    ap.add_argument("--spec-chunk", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--no-telemetry", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--dynamic-cache", action="store_true")
    ap.add_argument("--no-fold", action="store_true")
    ap.add_argument("--max-memory", default="", help="per-GPU GiB caps, e.g. 55,100")
    args = ap.parse_args()

    si, sn = (int(x) for x in args.shard.split("/"))
    with open(args.plan) as f:
        plan = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    mm = ({i: f"{g}GiB" for i, g in enumerate(args.max_memory.split(","))}
          if args.max_memory else None)
    eng = Engine(args.model, dtype=args.dtype, amateur_path=args.amateur,
                 static_cache=not args.dynamic_cache, gqa_fold=not args.no_fold, max_memory=mm)
    t_all = time.time()
    n_all = 0

    for unit in plan["units"]:
        task, regime, tag = unit["task"], unit["regime"], unit.get("tag", "x")
        items = load_task(task, **unit.get("task_args", {}))
        if unit.get("split"):
            items = [it for it in items if it["split"] == unit["split"]]
        if unit.get("families"):
            fam = set(unit["families"])
            items = [it for it in items if it["family"] in fam]
        if unit.get("limit"):
            items = items[: unit["limit"]]
        if unit.get("max_new"):
            for it in items:
                it["max_new"] = unit["max_new"]
        prompts = {it["id"]: eng.encode(it) for it in items}
        ppath = os.path.join(args.out, f"items__{task}.json")
        old = {}
        if os.path.exists(ppath):
            with open(ppath) as f:
                old = json.load(f)
        if any(k not in old for k in prompts):
            for it in items:
                old[it["id"]] = {"p": prompts[it["id"]], "family": it["family"],
                                 "split": it["split"], "meta": it["meta"]}
            tmp = ppath + f".tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(old, f)
            os.replace(tmp, ppath)

        base = os.path.join(args.out, f"{task}__{regime}__{tag}.jsonl")
        path = base if sn == 1 else f"{base}.shard{si}"
        done = set()
        d = os.path.dirname(base)
        for fn in os.listdir(d):
            if fn.startswith(os.path.basename(base)):
                with open(os.path.join(d, fn)) as f:
                    for line in f:
                        try:
                            r = json.loads(line)
                            done.add((r["key"], r["seed"], r["item_id"]))
                        except Exception:
                            pass
        seeds = unit["seeds"] if regime != "G" else unit["seeds"][:1]
        specs = [s for j, s in enumerate(unit["specs"]) if j % sn == si]
        print(f"[unit] {tag}/{task}/{regime}: {len(items)} items x {len(specs)} specs x "
              f"{len(seeds)} seeds ({len(done)} done)", flush=True)
        fout = open(path, "a", encoding="utf-8")
        specs = [sp for sp in specs if not (sp.get("cd") and eng.amateur is None)]
        K = args.spec_chunk
        for c in range(0, len(specs), K):
            chunk = specs[c: c + K]
            todo = [(sp, it, seed) for sp in chunk for seed in seeds for it in items
                    if (spec_key(sp), seed, it["id"]) not in done]
            if not todo:
                continue
            t0 = time.time()
            lens = [len(prompts[it["id"]]) for _, it, _ in todo]
            mx = [it["max_new"] for _, it, _ in todo]
            ntok = 0
            for b in make_batches(lens, mx, args.tok_budget, args.max_batch):
                bi = [todo[i] for i in b]
                trace = [] if args.trace else None
                res = eng.generate_safe([prompts[it["id"]] for _, it, _ in bi],
                                        [it["id"] for _, it, _ in bi],
                                        [sp for sp, _, _ in bi], regime, bi[0][1]["max_new"],
                                        [sd for _, _, sd in bi],
                                        collect=not args.no_telemetry, trace=trace)
                for (sp, it, seed), r in zip(bi, res):
                    r.update({"item_id": it["id"], "family": it["family"],
                              "split": it["split"], "seed": seed, "regime": regime,
                              "key": spec_key(sp), "label": sp["label"], "max_new": it["max_new"],
                              "text": eng.tok.decode(r["gen_ids"], skip_special_tokens=True)})
                    ntok += len(r["gen_ids"])
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                if trace:
                    with open(path + ".trace", "a") as tf:
                        for ev in trace:
                            sp, it, seed = bi[ev.pop("row")]
                            ev["item_id"], ev["key"], ev["seed"] = it["id"], spec_key(sp), seed
                            tf.write(json.dumps(ev) + "\n")
                fout.flush()
            n_all += len(todo)
            dt = time.time() - t0
            print(f"[{tag}/{task}/{regime}] specs {c}-{c+len(chunk)-1} "
                  f"({chunk[0]['label']} ...): {len(todo)} gens, {ntok} tok, {dt:.0f}s "
                  f"({ntok/max(dt,1e-9):.0f} tok/s) total {n_all} in "
                  f"{(time.time()-t_all)/60:.1f} min", flush=True)
        fout.close()
    print(f"[done] {n_all} generations in {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
