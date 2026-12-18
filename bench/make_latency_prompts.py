"""Prompt files of an exact token length for the latency benchmark.

  book_<ctx>.txt   natural prose (Project Gutenberg, PG-19 test split)
  loop_<ctx>.txt   one paragraph repeated to fill the context (worst case for DRY:
                   every position matches)
Each prompt leaves room for 300 generated tokens.
"""
import os
import sys

import pandas as pd
from transformers import AutoTokenizer

out = sys.argv[1]
tok = AutoTokenizer.from_pretrained(os.environ.get("TOKENIZER", "unsloth/Llama-3.2-3B-Instruct"))
df = pd.read_parquet(os.environ["PG19_TEST_PARQUET"])
text = max(df["text"], key=len)[5000:1_500_000]
ids = tok.encode(text, add_special_tokens=False)
para = tok.encode(text[20000:21200], add_special_tokens=False)
for ctx in (4096, 32768, 65536, 131072):
    n = ctx - 300
    with open(os.path.join(out, f"book_{ctx}.txt"), "w") as f:
        f.write(tok.decode(ids[:n]))
    rep = (para * (n // len(para) + 1))[:n]
    with open(os.path.join(out, f"loop_{ctx}.txt"), "w") as f:
        f.write(tok.decode(rep))
    print(ctx, n, len(ids) >= n)
