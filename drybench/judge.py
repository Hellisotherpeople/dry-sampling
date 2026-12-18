"""
drybench.judge -- blind LLM-judge evaluation through an OpenAI-compatible endpoint.

Two modes:

  pairs    blind A/B between two methods on the same (prompt, seed). The judge
           sees the prompt and both responses in random order and returns, per
           axis, A / B / tie. Axes: fluency, repetition, instruction-following,
           overall.
  single   MT-Bench style absolute grading (1-10) of one response.

    python -m drybench.judge pairs --root results/main/q7b --file loop__B__core.jsonl \
        --a DRY --b none --out results/judge/q7b_loopB_dry_vs_none.jsonl

The judge model never sees method names, and the order of the two responses is
randomised per pair with a fixed seed. This is an automatic proxy, reported as
such; it is not a human study.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request

PAIR_SYS = ("You are a careful, impartial evaluator of text written by AI assistants. "
            "You will be shown a user prompt and two responses, A and B, produced under "
            "different decoding settings. Judge only what is on the page.")

PAIR_TMPL = """[User prompt]
{prompt}

[Response A]
{a}

[Response B]
{b}

Compare the two responses on four axes. For each axis answer "A", "B" or "tie".

- fluency: which response reads as more fluent, coherent, well-formed text?
- repetition: which response is freer of degenerate repetition (verbatim loops, phrases or sentences repeated without purpose)? Repetition that the prompt explicitly asks for is not a defect.
- instruction: which response better does what the prompt asked, including any required format or content that must be reproduced exactly?
- overall: which response would a user prefer?

Responses may be cut off at a length limit; do not penalise that. Reply with a single JSON object and nothing else:
{{"fluency": "...", "repetition": "...", "instruction": "...", "overall": "...", "reason": "<one short sentence>"}}"""

SINGLE_SYS = "You are a helpful assistant."
SINGLE_TMPL = """[Instruction]
Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, you must rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "Rating: [[5]]".

[Question]
{prompt}

[The Start of Assistant's Answer]
{a}
[The End of Assistant's Answer]"""


def call(base, key, model, system, user, max_tokens=400, retries=6):
    body = json.dumps({"model": model, "temperature": 0.0, "max_tokens": max_tokens,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                msg = json.loads(r.read())["choices"][0]["message"]
                return msg.get("content") or ""
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                return f"__ERROR__ {type(e).__name__}"
            time.sleep(3 * (i + 1))
    return "__ERROR__"


def load(root, file):
    rows = []
    for p in sorted(glob.glob(os.path.join(root, file + "*"))):
        if p.endswith(".trace"):
            continue
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def prompts_of(root, task, tokenizer_dir):
    """Prompt text for display to the judge, decoded from the stored prompt ids."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    with open(os.path.join(root, f"items__{task}.json")) as f:
        items = json.load(f)
    out = {}
    for k, v in items.items():
        t = tok.decode(v["p"], skip_special_tokens=True)
        # drop chat-role words left over from the template
        t = re.sub(r"^(system\n.*?\n)?user\n", "", t, flags=re.S)
        t = re.sub(r"\n?assistant\n?$", "", t)
        out[k] = t.strip()
    return out


def clip(s, n=6000):
    return s if len(s) <= n else s[:n] + " [...]"


def parse_pair(txt):
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for ax in ("fluency", "repetition", "instruction", "overall"):
        v = str(d.get(ax, "")).strip().lower()
        out[ax] = "A" if v == "a" else "B" if v == "b" else "tie" if v.startswith("tie") else None
    out["reason"] = str(d.get("reason", ""))[:300]
    return out if all(out[a] for a in ("fluency", "repetition", "instruction", "overall")) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pairs", "single"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--a", default="")
    ap.add_argument("--b", default="none")
    ap.add_argument("--labels", default="", help="single mode: comma-separated method labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=os.environ.get("JUDGE_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--key-file", default=os.environ.get("JUDGE_API_KEY_FILE", "api.key"))
    ap.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "judge-model"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--clip", type=int, default=6000,
                    help="max characters of each response shown to the judge (pairs mode)")
    args = ap.parse_args()

    with open(args.key_file) as f:
        key = f.read().strip()
    task = args.file.split("__")[0]
    rows = [r for r in load(args.root, args.file) if not args.split or r["split"] == args.split]
    prompts = prompts_of(args.root, task, args.tokenizer)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["uid"])
                except Exception:  # noqa: BLE001
                    pass
    jobs = []
    if args.mode == "pairs":
        by = {}
        for r in rows:
            if r["label"] in (args.a, args.b):
                by.setdefault((r["item_id"], r["seed"]), {})[r["label"]] = r
        for (item, seed), d in sorted(by.items()):
            if args.a not in d or args.b not in d:
                continue
            uid = f"{item}|{seed}|{args.a}|{args.b}"
            if uid in done:
                continue
            h = int(hashlib.md5(uid.encode()).hexdigest(), 16)
            a_first = h % 2 == 0
            ra, rb = (d[args.a], d[args.b]) if a_first else (d[args.b], d[args.a])
            user = PAIR_TMPL.format(prompt=clip(prompts[item]), a=clip(ra["text"], args.clip),
                                    b=clip(rb["text"], args.clip))
            jobs.append({"uid": uid, "item_id": item, "seed": seed, "family": d[args.a]["family"],
                         "method_a": args.a, "method_b": args.b, "a_shown_first": a_first,
                         "sys": PAIR_SYS, "user": user})
    else:
        labels = [x for x in args.labels.split("|") if x]
        for r in rows:
            if r["label"] not in labels:
                continue
            uid = f"{r['item_id']}|{r['seed']}|{r['label']}"
            if uid in done:
                continue
            jobs.append({"uid": uid, "item_id": r["item_id"], "seed": r["seed"],
                         "family": r["family"], "label": r["label"], "sys": SINGLE_SYS,
                         "user": SINGLE_TMPL.format(prompt=clip(prompts[r["item_id"]]),
                                                    a=clip(r["text"], 12000))})
    if args.limit:
        random.Random(0).shuffle(jobs)
        jobs = jobs[: args.limit]
    print(f"[judge] {args.mode}: {len(jobs)} calls ({len(done)} already done)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    def work(j):
        # the judge may be a reasoning model: the limit must cover its reasoning and the verdict
        txt = call(args.base, key, args.model, j["sys"], j["user"], max_tokens=args.max_tokens)
        rec = {k: v for k, v in j.items() if k not in ("sys", "user")}
        rec["raw"] = txt[-1500:]
        if args.mode == "pairs":
            p = parse_pair(txt)
            if p:
                # map A/B back to method names
                for ax in ("fluency", "repetition", "instruction", "overall"):
                    v = p[ax]
                    if v == "tie":
                        rec[ax] = "tie"
                    else:
                        first = (v == "A")
                        rec[ax] = "a" if first == j["a_shown_first"] else "b"
                rec["reason"] = p["reason"]
                rec["ok"] = True
            else:
                rec["ok"] = False
        else:
            m = re.findall(r"\[\[(\d+(?:\.\d+)?)\]\]", txt)
            rec["rating"] = float(m[-1]) if m else None
            rec["ok"] = bool(m)
        return rec

    n = 0
    with open(args.out, "a") as fout, cf.ThreadPoolExecutor(args.workers) as ex:
        for rec in ex.map(work, jobs):
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            if n % 50 == 0:
                print(f"[judge] {n}/{len(jobs)}", flush=True)
    print(f"[judge] done {n}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
