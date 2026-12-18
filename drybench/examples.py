"""
drybench.examples -- worked examples for the appendix, taken verbatim from stored generations.

    python -m drybench.examples --root results/main --out paper_out/tables/tab_examples.tex
"""
import argparse
import glob
import json
import os
import re
import sys

from .tasks import extract_gsm8k


def load(root, model, pattern):
    rows = []
    for p in glob.glob(os.path.join(root, model, pattern)):
        if p.endswith(".trace"):
            continue
        with open(p) as f:
            rows += [json.loads(line) for line in f]
    return rows


def esc(s: str) -> str:
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"),
                 ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
        s = s.replace(a, b)
    s = s.replace("\\textbackslash\\{\\}", "\\textbackslash{}")
    s = re.sub(r"\n+", " $\\\\hookleftarrow$ ", s)
    return "".join(ch if ord(ch) < 128 else {"×": "$\\times$", "−": "-", "’": "'"}.get(ch, "?") for ch in s)


def clip(s, n):
    s = s.strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " [...]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    blocks = []

    # 1. GSM8K: why generation-only 4-gram blocking still breaks arithmetic
    rows = load(args.root, "q1.5b", "gsm8k__G__*.jsonl*")
    by = {}
    for r in rows:
        by.setdefault(r["item_id"], {})[json.dumps(json.loads(r["key"]), sort_keys=True)] = r
    items = json.load(open(os.path.join(args.root, "q1.5b", "items__gsm8k.json")))
    want = [("No intervention", lambda k: k["procs"] == []),
            ("No-repeat 4-gram, generated tokens only",
             lambda k: len(k["procs"]) == 1 and k["procs"][0].get("shape") == "hard" and k["procs"][0]["L"] == 3
             and k["procs"][0]["brk"] == "none" and k["procs"][0]["scope"] == "gen"),
            ("DRY (default)",
             lambda k: len(k["procs"]) == 1 and k["procs"][0].get("shape") == "exp" and k["procs"][0]["L"] == 2
             and k["procs"][0]["mult"] == 0.8 and k["procs"][0]["brk"] == "default"
             and k["procs"][0]["scope"] == "full" and k["procs"][0]["base"] == 1.75 and not k.get("cd"))]
    item = "gsm8k_0003"
    gold = items[item]["meta"]["gold"]
    body = []
    for name, pred in want:
        r = next((v for k, v in by.get(item, {}).items() if pred(json.loads(k))), None)
        if r is None:
            continue
        ans = extract_gsm8k(r["text"])
        ok = ans is not None and abs(ans - gold) < 1e-4
        body.append(f"\\textbf{{{name}}} (answer {ans:g}, {'correct' if ok else 'wrong'}) & "
                    f"{{\\ttfamily {esc(clip(r['text'], 620))}}} \\\\")
    if body:
        blocks.append(("GSM8K problem (Qwen2.5-1.5B, greedy; gold answer %g). Under hard blocking the model "
                       "cannot restate ``180 meters'' and continues with a different number." % gold, body))

    # 2. planted loop: what hard blocking does to the text
    rows = load(args.root, "q7b", "attack__G__*.jsonl*")
    by = {}
    for r in rows:
        by.setdefault(r["item_id"], {})[json.dumps(json.loads(r["key"]), sort_keys=True)] = r
    item = "attack_008"
    body = []
    for name, pred in want:
        r = next((v for k, v in by.get(item, {}).items() if pred(json.loads(k))), None)
        if r is None:
            continue
        body.append(f"\\textbf{{{name}}} & {{\\ttfamily {esc(clip(r['text'], 330))}}} \\\\")
    if body:
        blocks.append(("Planted-loop prompt (Qwen2.5-7B, greedy): the prompt lists ``Step 1'' to ``Step 3'' with "
                       "identical wording and asks the model to continue. Hard blocking does not stop the "
                       "repetition; the model evades the block by changing capitalization and spacing. DRY at "
                       "its default does not stop this loop either: every repeated line is short and bounded by "
                       "breakers (colon, newline), so no match is long enough to matter "
                       "(Appendix~\\ref{app:limitations}).", body))

    # 3. long-form: token-level penalties decay into loops of rare words
    try:
        from .metrics import periodic_runs
        from transformers import AutoTokenizer
        tokp = os.path.join(os.path.dirname(os.path.abspath(args.root)), "..", "models",
                            "Qwen__Qwen2.5-1.5B-Instruct")
        tok = AutoTokenizer.from_pretrained(os.path.normpath(tokp))
        rows = load(args.root, "q1.5b", "longform__B__*.jsonl*")
        body = []
        for name, lab in (("No intervention", "none"), ("Repetition penalty 1.2", "rep[1.2,full]"),
                          ("Frequency penalty 0.5", "freq[0.5,full]")):
            cands = sorted((r for r in rows if r["label"] == lab), key=lambda r: (r["item_id"], r["seed"]))
            for r in cands:
                m = periodic_runs(r["gen_ids"])
                if not m.any():
                    continue
                st = int(m.argmax())
                txt = tok.decode(r["gen_ids"][max(0, st - 22): st + 34])
                body.append(f"\\textbf{{{name}}} (token {st} of {len(r['gen_ids'])}) & "
                            f"{{\\ttfamily [...] {esc(txt)} [...]}} \\\\")
                break
        if body:
            blocks.append(("Long-form generation (Qwen2.5-1.5B, $T{=}0.7$, top-$p{=}0.9$): the text around the "
                           "start of the first degenerate loop. Without intervention the model repeats a "
                           "passage; under token-level penalties the text first decays into strings of rare "
                           "words and then loops on them.", body))
    except Exception as e:  # noqa: BLE001
        print(f"[examples] long-form block skipped: {e}")

    out = ["\\begin{table}[h]", "\\centering\\scriptsize",
           "\\caption{\\textbf{Worked examples}, verbatim from the stored generations "
           "($\\hookleftarrow$ marks a line break).}", "\\label{tab:examples}",
           "\\begin{tabularx}{\\linewidth}{@{}p{2.6cm}X@{}}", "\\toprule"]
    for i, (title, body) in enumerate(blocks):
        if i:
            out.append("\\midrule")
        out.append(f"\\multicolumn{{2}}{{@{{}}p{{\\linewidth}}@{{}}}}{{\\emph{{{title}}}}} \\\\[2pt]")
        out += body
    out += ["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(out))
    print(f"[examples] wrote {len(blocks)} blocks -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
