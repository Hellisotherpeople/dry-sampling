"""
drybench.trace_report -- what DRY penalises under each breaker set.

    python -m drybench.trace_report --root results/main/q7b --model models/Qwen__Qwen2.5-7B-Instruct \
        --out paper_out/trace_q7b.json

Uses the per-step traces written by `drybench.run --trace` (every penalised
token whose probability under the unmodified model was at least 1e-3).

A *structural false positive* is a decoding step at which the control lowers
the probability of a formatting token (whitespace, newline, punctuation or
markup only) that the unmodified model was about to emit with probability
>= 0.5. A *content hit* is the same event on a token containing letters or
digits.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import string
import sys
from collections import Counter, defaultdict

PUNCT = set(string.punctuation + "“”‘’—–…·•")


def category(text: str) -> str:
    if text.strip() == "":
        return "whitespace"
    core = text.strip()
    if all(ch in PUNCT or ch.isspace() for ch in core):
        return "markup"
    if any(ch.isdigit() for ch in core) and not any(ch.isalpha() for ch in core):
        return "number"
    return "word"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="trace")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    vt = {}

    def text_of(t):
        if t not in vt:
            vt[t] = tok.decode([t])
        return vt[t]

    report = {}
    for path in sorted(glob.glob(os.path.join(args.root, f"*__{args.tag}.jsonl"))):
        task, regime, _ = os.path.basename(path).split(".jsonl")[0].split("__")
        with open(os.path.join(args.root, f"items__{task}.json")) as f:
            items = json.load(f)
        recs = {}
        steps = Counter()
        gens = Counter()
        label = {}
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                recs[(r["item_id"], r["key"], r["seed"])] = r
                steps[r["key"]] += r.get("steps", len(r["gen_ids"]))
                gens[r["key"]] += 1
                label[r["key"]] = r["label"]
        agg = defaultdict(lambda: defaultdict(float))
        examples = defaultdict(list)
        tp = path + ".trace"
        if os.path.exists(tp):
            with open(tp) as f:
                for line in f:
                    ev = json.loads(line)
                    k = ev["key"]
                    a = agg[k]
                    a["events"] += 1
                    hit = {"whitespace": 0, "markup": 0, "number": 0, "word": 0}
                    for t, pen, pb, pm in zip(ev["tokens"], ev["pen"], ev["p_base"], ev["p_mod"]):
                        c = category(text_of(t))
                        a["tok_" + c] += 1
                        a["mass_" + c] += max(0.0, pb - pm)
                        if pb >= 0.5:
                            hit[c] = 1
                            if c in ("whitespace", "markup"):
                                rec = recs.get((ev["item_id"], k, ev["seed"]))
                                if rec is not None and len(examples[k]) < 400:
                                    ctx = (items[ev["item_id"]]["p"] + rec["gen_ids"])[: len(items[ev["item_id"]]["p"]) + ev["step"]]
                                    examples[k].append({
                                        "item_id": ev["item_id"], "family": rec["family"], "step": ev["step"],
                                        "context": tok.decode(ctx[-14:]), "token": text_of(t),
                                        "penalty": None if pen > 1e8 else round(pen, 2),
                                        "p_base": round(pb, 3), "p_mod": round(pm, 4),
                                        "sampled": text_of(ev["sampled"])})
                    a["fp_struct"] += 1 if (hit["whitespace"] or hit["markup"]) else 0
                    a["hit_content"] += 1 if (hit["number"] or hit["word"]) else 0
        for k in gens:
            a = agg[k]
            n = max(steps[k], 1)
            row = {"label": label[k], "gens": gens[k], "steps": steps[k],
                   "act_per_1k": 1000 * a["events"] / n,
                   "fp_struct_per_1k": 1000 * a["fp_struct"] / n,
                   "hit_content_per_1k": 1000 * a["hit_content"] / n}
            for c in ("whitespace", "markup", "number", "word"):
                row[f"tok_{c}_per_1k"] = 1000 * a["tok_" + c] / n
                row[f"mass_{c}_per_1k"] = 1000 * a["mass_" + c] / n
            ex = sorted(examples[k], key=lambda e: -(e["p_base"] - e["p_mod"]))
            seen, keep = set(), []
            for e in ex:
                if (e["item_id"], e["token"]) in seen:
                    continue
                seen.add((e["item_id"], e["token"]))
                keep.append(e)
                if len(keep) >= 12:
                    break
            row["examples"] = keep
            report.setdefault(f"{task}__{regime}", {})[label[k]] = row
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    for unit, rows in report.items():
        print("==", unit)
        for lab, r in rows.items():
            print(f"  {lab:<28} act/1k={r['act_per_1k']:.1f} structFP/1k={r['fp_struct_per_1k']:.2f} "
                  f"content/1k={r['hit_content_per_1k']:.2f}")


if __name__ == "__main__":
    sys.exit(main())
