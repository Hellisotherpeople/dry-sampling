"""
drybench.engine -- model loading and the batched sampling loop.

One loop serves every method. Per decoding step:

    raw logits  ->  [contrastive decoding]  ->  method processors  ->  regime
    (temperature, top-p)  ->  sample

Sampling uses inverse-CDF with a per-row, pre-drawn uniform stream keyed on
(seed, item id), so a generation does not depend on which other prompts shared
its batch (up to floating-point effects of padding).

Telemetry (per row, summed over that row's decoding steps) measures how far a
method moves the model's own next-token distribution:

    tv_sum     sum_t  TV(p_base, p_method)
    kl_sum     sum_t  KL(p_method || p_base)
    act_steps  number of steps with TV > 1e-4
    flip_steps number of steps where the argmax changed
    base_lp    sum_t  log p_base(sampled token)
"""

from __future__ import annotations

import gc
import os
import time
import zlib
from typing import Dict, List, Optional

import numpy as np
import torch

from .samplers import Ctx, Temperature, TopP, build_procs, spec_key

REGIMES = {
    "A": {"temperature": 1.0, "top_p": 1.0},      # pure ancestral sampling
    "B": {"temperature": 0.7, "top_p": 0.9},      # common deployment default
    "C": {"temperature": 0.3, "top_p": 1.0},      # low temperature
    "G": {"temperature": 0.0, "top_p": 1.0},      # greedy
}

# chat-template keyword arguments needed to get a plain answer out of a model
CHAT_KWARGS = {
    "gpt-oss": {"reasoning_effort": "low"},
    "Qwen3": {"enable_thinking": False},
}


_FOLD_INSTALLED = False


def install_gqa_fold():
    """
    Decode-time attention without the grouped-query K/V expansion.

    With a padding mask present, transformers' SDPA path first materialises
    `repeat_kv(key)` / `repeat_kv(value)`, i.e. copies the whole cache
    (num_heads / num_kv_heads) times at every layer of every step. For a single
    new token this is unnecessary: the G query heads that share a KV head can be
    folded into the query-length axis, so attention reads the cache in place.
    The result is mathematically identical (checked in test_engine.py); prefill
    and every other case fall through to the stock implementation.
    """
    global _FOLD_INSTALLED
    if _FOLD_INSTALLED:
        return
    import torch.nn.functional as F
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def gqa_fold(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                 is_causal=None, **kwargs):
        G = getattr(module, "num_key_value_groups", 1)
        if (G > 1 and query.shape[2] == 1 and attention_mask is not None
                and kwargs.get("position_bias") is None and not module.training):
            B, H, _, D = query.shape
            q = query.reshape(B, H // G, G, D)
            out = F.scaled_dot_product_attention(q, key, value, attn_mask=attention_mask,
                                                 dropout_p=0.0, scale=scaling)
            return out.reshape(B, H, 1, -1).transpose(1, 2).contiguous(), None
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      dropout=dropout, scaling=scaling, is_causal=is_causal,
                                      **kwargs)

    AttentionInterface.register("sdpa", gqa_fold)
    _FOLD_INSTALLED = True


def chat_kwargs_for(model_path: str) -> dict:
    for k, v in CHAT_KWARGS.items():
        if k.lower() in model_path.lower():
            return dict(v)
    return {}


def uniform_stream(seed: int, item_id: str, n: int) -> np.ndarray:
    rng = np.random.default_rng([int(seed), zlib.crc32(item_id.encode("utf-8"))])
    return rng.random(n)


class Engine:
    def __init__(self, model_path: str, dtype: str = "bfloat16",
                 amateur_path: Optional[str] = None, device_map="auto",
                 static_cache: bool = True, gqa_fold: bool = True,
                 max_memory: Optional[dict] = None, prefill_bytes: float = 3e9):
        self.static_cache = static_cache
        self.prefill_bytes = prefill_bytes
        if gqa_fold:
            install_gqa_fold()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_path)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32,
              "auto": "auto"}[dtype]
        kw = {"max_memory": max_memory} if max_memory else {}
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=td,
                                                          device_map=device_map, **kw)
        self.model.eval()
        self.device = torch.device("cuda:0")
        self.pad = int(self.tok.pad_token_id)
        eos = set()
        for src in (getattr(self.model.generation_config, "eos_token_id", None),
                    self.tok.eos_token_id):
            if src is None:
                continue
            eos.update([int(src)] if isinstance(src, int) else [int(x) for x in src])
        self.eos = torch.tensor(sorted(eos), device=self.device)
        self.n_tok = len(self.tok)
        self.chat_kwargs = chat_kwargs_for(model_path)
        self.amateur = None
        if amateur_path:
            self.amateur = AutoModelForCausalLM.from_pretrained(
                amateur_path, dtype=td, device_map={"": 0})
            self.amateur.eval()
        print(f"[engine] loaded {model_path} in {time.time()-t0:.0f}s "
              f"(vocab={self.n_tok}, eos={sorted(eos)}, amateur={amateur_path})", flush=True)

    # ------------------------------------------------------------------ #
    def _prefill(self, model, ids, attn, T0: int, max_len: int):
        """
        Run the prompt through the model in chunks along the time axis. The prompt
        pass with a padding mask materialises [B, heads, chunk, T0] attention
        scores, so the chunk length is chosen to bound that tensor.
        """
        B = ids.shape[0]
        H = getattr(model.config, "num_attention_heads", 32)
        S = int(self.prefill_bytes / max(1, B * H * T0 * 2))
        S = max(16, min(S, T0))
        cache = self._new_cache(model, max_len)
        pos, out = 0, None
        while pos < T0:
            end = min(T0, pos + S)
            out = model(input_ids=ids[:, pos:end], attention_mask=attn[:, :end],
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            pos = end
        return out.logits[:, -1, :], cache

    # ------------------------------------------------------------------ #
    def _new_cache(self, model, max_len: int):
        if not self.static_cache:
            return None
        from transformers import StaticCache
        return StaticCache(config=model.config, max_cache_len=max_len)

    # ------------------------------------------------------------------ #
    def encode(self, item: dict) -> List[int]:
        if item.get("raw") is not None:
            ids = self.tok.encode(item["raw"], add_special_tokens=True)
        else:
            text = self.tok.apply_chat_template(item["messages"], tokenize=False,
                                                add_generation_prompt=True, **self.chat_kwargs)
            ids = self.tok.encode(text, add_special_tokens=False)
        return ids

    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def generate(self, prompts: List[List[int]], item_ids: List[str], spec,
                 regime: str, max_new: int, seed, collect: bool = True,
                 trace: Optional[list] = None) -> List[dict]:
        """
        `spec` and `seed` may be a single value or one per row. Rows are grouped by
        method internally, so one forward pass can serve several methods at once;
        each method's processors only ever see their own rows.
        """
        dev = self.device
        B = len(prompts)
        specs = spec if isinstance(spec, list) else [spec] * B
        seeds = list(seed) if isinstance(seed, (list, tuple)) else [seed] * B
        keys = [spec_key(s) for s in specs]
        order = sorted(range(B), key=lambda i: keys[i])
        prompts = [prompts[i] for i in order]
        item_ids = [item_ids[i] for i in order]
        specs = [specs[i] for i in order]
        seeds = [seeds[i] for i in order]
        keys = [keys[i] for i in order]

        lens = [len(p) for p in prompts]
        T0 = max(lens)
        ids = torch.full((B, T0 + max_new), self.pad, dtype=torch.long, device=dev)
        attn = torch.zeros((B, T0 + max_new), dtype=torch.long, device=dev)
        for b, p in enumerate(prompts):
            ids[b, T0 - len(p): T0] = torch.tensor(p, device=dev)
            attn[b, T0 - len(p): T0] = 1
        start = torch.tensor([T0 - n for n in lens], device=dev)

        reg = REGIMES[regime]
        greedy = reg["temperature"] == 0.0
        u = None
        if not greedy:
            u = torch.tensor(np.stack([uniform_stream(sd, i, max_new)
                                       for sd, i in zip(seeds, item_ids)]),
                             dtype=torch.float64, device=dev)

        # A preallocated cache: the default DynamicCache re-concatenates (copies) the
        # whole key/value store at every step, which dominates the step time at
        # large batch sizes.
        raw, past = self._prefill(self.model, ids, attn, T0, T0 + max_new)
        raw = raw.float().to(dev)
        V = raw.shape[-1]

        # ---- method groups ------------------------------------------------ #
        groups = []
        s = 0
        while s < B:
            e = s
            while e < B and keys[e] == keys[s]:
                e += 1
            g_ctx = Ctx(ids=ids[s:e], cur=T0, start=start[s:e], gen_start=T0, vocab=V)
            procs = build_procs(specs[s], self.tok, seed=int(seeds[s]), collect=collect)
            for p in procs:
                p.reset(g_ctx)
            groups.append({"s": s, "e": e, "ctx": g_ctx, "procs": procs, "cd": specs[s].get("cd")})
            s = e
        any_cd = any(g["cd"] for g in groups)
        a_past = a_raw = None
        if any_cd:
            assert self.amateur is not None, "contrastive decoding needs an amateur model"
            a_raw, a_past = self._prefill(self.amateur, ids, attn, T0, T0 + max_new)
            a_raw = a_raw.float()
        has_method = torch.zeros(B, dtype=torch.bool, device=dev)
        for g in groups:
            if g["procs"] or g["cd"]:
                has_method[g["s"]: g["e"]] = True
        any_method = bool(has_method.any())

        ctx = Ctx(ids=ids, cur=T0, start=start, gen_start=T0, vocab=V)
        regime_procs = []
        if not greedy and reg["temperature"] != 1.0:
            regime_procs.append(Temperature(reg["temperature"]))
        if not greedy and reg["top_p"] < 1.0:
            regime_procs.append(TopP(reg["top_p"]))

        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        gen_len = torch.zeros(B, dtype=torch.long, device=dev)
        hit_eos = torch.zeros(B, dtype=torch.bool, device=dev)
        tm = {k: torch.zeros(B, dtype=torch.float64, device=dev)
              for k in ("tv_sum", "kl_sum", "act_steps", "flip_steps", "base_lp", "steps")}

        for step in range(max_new):
            if V > self.n_tok:
                raw[:, self.n_tok:] = float("-inf")      # never emit unused embedding rows
            parts = []
            for g in groups:
                zg = raw[g["s"]: g["e"]]
                if g["cd"]:
                    ag = a_raw[g["s"]: g["e"]]
                    Vc = min(V, ag.shape[-1])
                    logp = zg.log_softmax(-1)
                    cut = logp.max(-1, keepdim=True).values + float(np.log(g["cd"]["alpha"]))
                    zc = torch.full_like(zg, float("-inf"))
                    zc[:, :Vc] = (1.0 + g["cd"]["beta"]) * zg[:, :Vc] - g["cd"]["beta"] * ag[:, :Vc]
                    zg = zc.masked_fill(logp < cut, float("-inf"))
                g["ctx"].cur = ctx.cur
                for p in g["procs"]:
                    zg = p(g["ctx"], zg)
                parts.append(zg)
            z = parts[0] if len(parts) == 1 else torch.cat(parts, 0)

            zz = z
            for p in regime_procs:
                zz = p(ctx, zz)
            if greedy:
                nxt = zz.argmax(-1)
            else:
                cdf = zz.double().softmax(-1).cumsum(-1)
                tgt = (u[:, step] * cdf[:, -1]).clamp_min(1e-300)
                nxt = torch.searchsorted(cdf, tgt[:, None]).squeeze(1).clamp_(max=V - 1)
                del cdf

            if collect:
                act = (~finished).double()
                lp_b = raw.log_softmax(-1)
                tm["steps"] += act
                tm["base_lp"] += act * lp_b.gather(1, nxt[:, None]).squeeze(1).double()
                if any_method:
                    lp_m = z.log_softmax(-1)
                    pb, pm = lp_b.exp(), lp_m.exp()
                    tv = 0.5 * (pb - pm).abs().sum(-1).double()
                    fin = pm > 0
                    kl = (pm * (torch.where(fin, lp_m, torch.zeros_like(lp_m))
                                - torch.where(fin, lp_b, torch.zeros_like(lp_b)))).sum(-1).double()
                    tm["tv_sum"] += act * tv
                    tm["kl_sum"] += act * kl
                    tm["act_steps"] += act * (tv > 1e-4).double()
                    tm["flip_steps"] += act * (raw.argmax(-1) != z.argmax(-1)).double()
                    if trace is not None:
                        pen = raw - z
                        pen = torch.where(torch.isfinite(z), pen, torch.full_like(pen, 1e9))
                        w = (pen > 1e-6) & (pb > 1e-3)
                        for b in torch.nonzero(w.any(1) & ~finished).flatten().tolist():
                            tk = torch.nonzero(w[b]).flatten()
                            trace.append({"row": order[b], "step": step,
                                          "tokens": tk.tolist(),
                                          "pen": [float(x) for x in pen[b, tk]],
                                          "p_base": [float(x) for x in pb[b, tk]],
                                          "p_mod": [float(x) for x in pm[b, tk]],
                                          "sampled": int(nxt[b])})
                    del lp_m, pb, pm, fin
                del lp_b

            nxt = torch.where(finished, torch.full_like(nxt, self.pad), nxt)
            is_eos = torch.isin(nxt, self.eos) & ~finished
            gen_len += (~finished & ~is_eos).long()
            hit_eos |= is_eos
            finished |= is_eos
            ids[:, ctx.cur] = nxt
            attn[:, ctx.cur] = 1
            ctx.cur += 1
            if bool(finished.all()) or step == max_new - 1:
                break
            out = self.model(input_ids=nxt[:, None], attention_mask=attn[:, :ctx.cur],
                             past_key_values=past, use_cache=True)
            past = out.past_key_values
            raw = out.logits[:, -1, :].float().to(dev)
            if any_cd:
                a_out = self.amateur(input_ids=nxt[:, None], attention_mask=attn[:, :ctx.cur],
                                     past_key_values=a_past, use_cache=True)
                a_past = a_out.past_key_values
                a_raw = a_out.logits[:, -1, :].float()

        gl = gen_len.tolist()
        he = hit_eos.tolist()
        tmc = {k: v.tolist() for k, v in tm.items()}
        res = [None] * B
        for g in groups:
            ptc = {}
            for p in g["procs"]:
                ptc.update({k: v.tolist() for k, v in p.telemetry().items()})
            for b in range(g["s"], g["e"]):
                r = {"gen_ids": ids[b, T0: T0 + gl[b]].tolist(), "hit_eos": bool(he[b]),
                     "n_prompt": lens[b]}
                if collect:
                    for k in tmc:
                        r[k] = round(tmc[k][b], 5)
                    for k in ptc:
                        r[k] = round(ptc[k][b - g["s"]], 3)
                res[order[b]] = r
        del past, out
        return res

    # ------------------------------------------------------------------ #
    def generate_safe(self, prompts, item_ids, spec, regime, max_new, seed, **kw):
        """Halve the batch on OOM (after the failed attempt's tensors are released)."""
        try:
            return self.generate(prompts, item_ids, spec, regime, max_new, seed, **kw)
        except torch.OutOfMemoryError:
            pass
        except RuntimeError as e:
            if not any(t in str(e) for t in ("out of memory", "CUBLAS", "MemoryAllocation")):
                raise
        gc.collect()
        torch.cuda.empty_cache()
        n = len(prompts)
        if n == 1:
            raise RuntimeError("out of memory with a single row")
        h = n // 2
        sp = spec if isinstance(spec, list) else [spec] * n
        sd = list(seed) if isinstance(seed, (list, tuple)) else [seed] * n
        print(f"[engine] OOM at batch {n}; splitting", flush=True)
        return (self.generate_safe(prompts[:h], item_ids[:h], sp[:h], regime, max_new, sd[:h], **kw)
                + self.generate_safe(prompts[h:], item_ids[h:], sp[h:], regime, max_new, sd[h:], **kw))


def make_batches(lengths: List[int], max_new_list: List[int], tok_budget: int, max_batch: int,
                 waste: float = 1.25):
    """
    Pack length-sorted items into batches. A batch is closed when it would exceed
    `max_batch` rows or the (rows x padded length) token budget, or when padding
    would inflate it by more than `waste` over the real token count.
    """
    order = sorted(range(len(lengths)), key=lambda i: (max_new_list[i], lengths[i]), reverse=True)
    batches, cur = [], []
    cur_T, cur_real = 0, 0
    for i in order:
        T = lengths[i] + max_new_list[i]
        newT = max(cur_T, T)
        n = len(cur) + 1
        if cur and (n > max_batch or n * newT > tok_budget
                    or max_new_list[i] != max_new_list[cur[0]]
                    or n * newT > waste * (cur_real + T)):
            batches.append(cur)
            cur, cur_T, cur_real = [], 0, 0
            newT = T
        cur.append(i)
        cur_T, cur_real = newT, cur_real + T
    if cur:
        batches.append(cur)
    return batches
