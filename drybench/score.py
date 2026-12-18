"""
drybench.score -- turn raw generations into one scalar row per generation.

    python -m drybench.score --root results/main --out scored/main.csv.gz [--jobs 64]

Walks <root>/<model>/<task>__<regime>__<tag>.jsonl[.shardK], recomputes every
loop metric from the stored token ids (prompt ids come from items__<task>.json,
written by the worker) and applies the task's objective scorer. No number in
the paper is typed by hand; they all come from this file's output.
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
import sys
from multiprocessing import Pool

from . import metrics
from .tasks import SCORERS

_ITEMS = {}

TELEMETRY = ["tv_sum", "kl_sum", "act_steps", "flip_steps", "base_lp", "steps",
             "sm_active_steps", "sm_pen_tokens", "sm_max_match", "sm_sum_match"]


def _load_items(path):
    if path not in _ITEMS:
        with open(path) as f:
            _ITEMS[path] = json.load(f)
    return _ITEMS[path]


def _score_file(arg):
    path, model, loop_metrics = arg
    fn = os.path.basename(path).split(".jsonl")[0]
    task, regime, tag = fn.split("__")
    items = _load_items(os.path.join(os.path.dirname(path), f"items__{task}.json"))
    scorer = SCORERS.get(task)
    rows = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            it = items[r["item_id"]]
            row = {"model": model, "task": task, "regime": regime, "tag": tag,
                   "label": r["label"], "key": r["key"], "seed": r["seed"],
                   "item_id": r["item_id"], "family": r["family"], "split": r["split"],
                   "hit_eos": int(r["hit_eos"]), "n_prompt": r["n_prompt"]}
            if loop_metrics:
                row.update(metrics.all_metrics(r["gen_ids"], it["p"], r["text"], r["hit_eos"],
                                               r.get("max_new", 256)))
            else:
                row["gen_len"] = len(r["gen_ids"])
            for k in TELEMETRY:
                if k in r:
                    row[k] = r[k]
            if scorer is not None:
                txt = r["text"]
                if "assistantfinal" in txt:          # gpt-oss: score the final channel only
                    txt = txt.split("assistantfinal")[-1]
                row.update(scorer({"family": r["family"], "meta": it["meta"]}, txt))
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--no-loop-metrics", action="store_true")
    args = ap.parse_args()

    want = set(t for t in args.tasks.split(",") if t)
    files = []
    for path in sorted(glob.glob(os.path.join(args.root, "*", "*.jsonl*"))):
        if path.endswith(".trace") or ".tmp" in path:
            continue
        task = os.path.basename(path).split("__")[0]
        if want and task not in want:
            continue
        files.append((path, os.path.basename(os.path.dirname(path)), not args.no_loop_metrics))
    print(f"[score] {len(files)} files", flush=True)
    with Pool(min(args.jobs, max(1, len(files)))) as pool:
        chunks = pool.map(_score_file, files, chunksize=1)
    rows = [r for c in chunks for r in c]
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    op = gzip.open if args.out.endswith(".gz") else open
    with op(args.out, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"[score] wrote {len(rows)} rows -> {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
