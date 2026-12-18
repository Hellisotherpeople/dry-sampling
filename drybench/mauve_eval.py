"""
drybench.mauve_eval -- MAUVE against human continuations (standard protocol).

    python -m drybench.mauve_eval --root results/main/q7b --out results/side/mauve_q7b.json

Prompts are the first 30 words of held-out WikiText-103 passages; the reference
set is the human continuation of the same passages (words 31-260). Features are
the GPT-2 large hidden state of the last token (Pillutla et al., 2021), computed
once per text; MAUVE itself is averaged over three clustering seeds.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch


@torch.inference_mode()
def featurize(texts, tok, model, device, max_len=256, bs=64):
    enc = [tok.encode(t, truncation=True, max_length=max_len) or [tok.eos_token_id] for t in texts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = np.zeros((len(enc), model.config.hidden_size), dtype=np.float32)
    for s in range(0, len(order), bs):
        idx = order[s: s + bs]
        L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), tok.eos_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(enc[i])] = torch.tensor(enc[i])
            att[r, : len(enc[i])] = 1
        h = model(input_ids=ids.to(device), attention_mask=att.to(device)).last_hidden_state
        last = att.sum(1) - 1
        out[idx] = h[torch.arange(len(idx)), last.to(device)].float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--featurizer", default="gpt2-large")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--regime", default="A", help="decoding regime of the generations to score")
    args = ap.parse_args()
    import mauve
    from transformers import AutoModel, AutoTokenizer
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.featurizer)
    model = AutoModel.from_pretrained(args.featurizer).to(device).eval()

    with open(os.path.join(args.root, "items__webtext.json")) as f:
        items = json.load(f)
    by = {}
    for p in glob.glob(os.path.join(args.root, f"webtext__{args.regime}__*.jsonl*")):
        if p.endswith(".trace"):
            continue
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                by.setdefault(r["label"], {})[r["item_id"]] = r["text"]
    ids = sorted(set.intersection(*[set(v) for v in by.values()]))
    human = [" ".join(items[i]["meta"]["human"].split()[30:]) for i in ids]
    ph = featurize(human, tok, model, device)
    out = {"n": len(ids), "regime": args.regime}
    seeds = [int(s) for s in args.seeds.split(",")]
    for lab, d in sorted(by.items()):
        qf = featurize([d[i] if d[i].strip() else "." for i in ids], tok, model, device)
        vals = [float(mauve.compute_mauve(p_features=ph, q_features=qf, seed=sd, verbose=False).mauve)
                for sd in seeds]
        out[lab] = {"mauve": float(np.mean(vals)), "runs": vals}
        print(f"{lab:<45} MAUVE={out[lab]['mauve']:.3f}  {['%.3f' % v for v in vals]}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
