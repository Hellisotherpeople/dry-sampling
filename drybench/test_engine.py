"""
Numerical check of the fast decode path (preallocated cache + folded GQA
attention) against stock transformers (DynamicCache + stock SDPA).

    python -m drybench.test_engine <model_dir>

The fast path also uses a chunked prompt pass (forced to many small chunks
here). Both paths are teacher-forced on the same token sequence, with a left-padded
batch, and their next-token logits are compared at every step.
"""
import sys
import time

import torch

from .engine import Engine
from .tasks import load_task


@torch.inference_mode()
def run(eng, prompts, forced, static, chunk_bytes=2e7):
    dev = eng.device
    B, steps = len(prompts), forced.shape[1]
    lens = [len(p) for p in prompts]
    T0 = max(lens)
    ids = torch.full((B, T0 + steps), eng.pad, dtype=torch.long, device=dev)
    attn = torch.zeros((B, T0 + steps), dtype=torch.long, device=dev)
    for b, p in enumerate(prompts):
        ids[b, T0 - len(p): T0] = torch.tensor(p, device=dev)
        attn[b, T0 - len(p): T0] = 1
    eng.static_cache = static
    eng.prefill_bytes = 3e12 if not static else chunk_bytes     # stock: one full prompt pass
    first, past = eng._prefill(eng.model, ids, attn, T0, T0 + steps)
    logs = [first.float()]
    torch.cuda.synchronize()
    t0 = time.time()
    for s in range(steps - 1):
        cur = T0 + s
        ids[:, cur] = forced[:, s]
        attn[:, cur] = 1
        out = eng.model(input_ids=forced[:, s: s + 1], attention_mask=attn[:, : cur + 1],
                        past_key_values=past, use_cache=True)
        past = out.past_key_values
        logs.append(out.logits[:, -1].float())
    torch.cuda.synchronize()
    return torch.stack(logs, 1), (time.time() - t0) / (steps - 1)


if __name__ == "__main__":
    model = sys.argv[1]
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    items = load_task("loop", split="test")[:B]
    steps = 48

    dtype = sys.argv[3] if len(sys.argv) > 3 else "bfloat16"
    eng = Engine(model, dtype=dtype, gqa_fold=False)
    prompts = [eng.encode(it) for it in items]
    g = torch.Generator().manual_seed(0)
    forced = torch.randint(1000, 20000, (len(prompts), steps), generator=g).to(eng.device)
    ref, t_ref = run(eng, prompts, forced, static=False)
    # stock path, greedy continuation tokens are more realistic than random ones
    forced = ref.argmax(-1)
    ref, t_ref = run(eng, prompts, forced, static=False)

    from .engine import install_gqa_fold
    install_gqa_fold()
    new, t_new = run(eng, prompts, forced, static=True)
    d = (ref - new).abs()
    agree = (ref.argmax(-1) == new.argmax(-1)).float().mean().item()
    pr, pn = ref.softmax(-1), new.softmax(-1)
    tv = 0.5 * (pr - pn).abs().sum(-1)
    print(f"[test_engine] {model}: B={len(prompts)} steps={steps} dtype={dtype}")
    print(f"  max |dlogit| = {d.max().item():.4f}   mean |dlogit| = {d.mean().item():.5f}")
    print(f"  mean TV(stock, fast) = {tv.mean().item():.5f}   max TV = {tv.max().item():.4f}")
    print(f"  argmax agreement = {100*agree:.2f}%")
    print(f"  ms/step: stock {1000*t_ref:.1f}   fast {1000*t_new:.1f}   speedup {t_ref/t_new:.2f}x")
