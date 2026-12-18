"""
drybench.samplers -- batched, GPU-vectorised repetition controls.

Everything a method does to the next-token logits lives here, so that every
method in the paper runs through one code path.

The central object is `SuffixMatch`, a single processor that spans the whole
"nearest-neighbour" family between hard no-repeat n-gram blocking and DRY:

    shape     hard | const | linear | exp     (how the penalty depends on match length)
    L         minimum matched-suffix length that triggers the penalty
    breakers  token-id set that (a) stops a match and (b) is never penalised
    scope     full (prompt + generation) | gen (generated tokens only)

    hard,  breakers=none, scope=full, L=n-1  ==  transformers NoRepeatNGramLogitsProcessor(n)
    exp,   breakers=default, scope=full      ==  DRY as shipped in text-generation-webui

Both identities are checked bit-for-bit in tests/test_equivalence.py against the
upstream reference implementations.

Processor protocol
------------------
    proc.reset(ctx)            once per batch, before the first step
    proc(ctx, logits) -> logits    once per decoding step

`ctx` is a `Ctx`: the (left-padded) token buffer for the batch and bookkeeping.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

NEG_INF = float("-inf")


# --------------------------------------------------------------------------- #
#  Context                                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class Ctx:
    ids: torch.Tensor          # [B, Tmax] long, left-padded prompt then generated tokens
    cur: int                   # number of valid columns (tokens so far)
    start: torch.Tensor        # [B] first non-pad column of each row
    gen_start: int             # column of the first generated token
    vocab: int

    @property
    def B(self) -> int:
        return self.ids.shape[0]

    def lower(self, scope: str, rng: int = 0) -> torch.Tensor:
        """First column each row may look at, for a given scope / range."""
        if scope == "gen":
            lo = torch.full_like(self.start, self.gen_start)
        elif scope == "full":
            lo = self.start.clone()
        else:
            raise ValueError(scope)
        if rng and rng > 0:
            lo = torch.clamp(lo, min=self.cur - rng)
        return lo


class Proc:
    name = "proc"

    def reset(self, ctx: Ctx) -> None:  # noqa: D401
        pass

    def __call__(self, ctx: Ctx, logits: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def telemetry(self) -> Dict[str, torch.Tensor]:
        return {}


# --------------------------------------------------------------------------- #
#  The suffix-match family: n-gram blocking ... DRY                            #
# --------------------------------------------------------------------------- #
class SuffixMatch(Proc):
    """
    For every candidate token v, let n(v) be the length of the longest suffix of
    the context that (a) also occurs earlier in the context, (b) was followed
    there by v, and (c) contains no sequence-breaker token. If n(v) >= L and v
    is not itself a breaker, the logit of v is reduced by

        hard    : infinity               (no-repeat (L+1)-gram blocking)
        const   : mult                   (soft fixed-n n-gram penalty)
        linear  : mult * (n - L + 1)
        exp     : mult * base**(n - L)   (DRY)

    State: m[b, i] = length of the longest common breaker-free suffix of
    ids[b, :i+1] and ids[b, :t+1] (t = last column), capped at `cap`. It obeys

        m_t[i] = m_{t-1}[i-1] + 1   if ids[i] == ids[t] and ids[t] not a breaker
               = 0                  otherwise

    so one decoding step costs one vectorised pass over the context.
    """

    name = "suffix"

    def __init__(self, shape: str = "exp", mult: float = 0.8, base: float = 1.75,
                 L: int = 2, breaker_ids: Optional[Sequence[int]] = None,
                 scope: str = "full", rng: int = 0, cap: int = 50,
                 exempt_breaker_candidates: bool = True, collect: bool = True):
        assert shape in ("hard", "const", "linear", "exp")
        self.shape, self.mult, self.base, self.L = shape, float(mult), float(base), int(L)
        self.breaker_list = sorted(set(int(x) for x in (breaker_ids or [])))
        self.scope, self.rng, self.cap = scope, int(rng), int(cap)
        self.exempt = exempt_breaker_candidates
        self.collect = collect
        self.m: Optional[torch.Tensor] = None
        self.isbrk: Optional[torch.Tensor] = None
        self._t = -1

    # -- state ------------------------------------------------------------- #
    def reset(self, ctx: Ctx) -> None:
        dev = ctx.ids.device
        self.m = torch.zeros(ctx.ids.shape, dtype=torch.int16, device=dev)
        self.isbrk = torch.zeros(ctx.vocab, dtype=torch.bool, device=dev)
        if self.breaker_list:
            idx = torch.tensor([i for i in self.breaker_list if i < ctx.vocab], device=dev)
            self.isbrk[idx] = True
        self._t = -1
        B = ctx.B
        z = lambda dt=torch.float32: torch.zeros(B, dtype=dt, device=dev)  # noqa: E731
        self.tm = {"sm_active_steps": z(), "sm_pen_tokens": z(), "sm_max_match": z(),
                   "sm_sum_match": z()}

    def _advance(self, ctx: Ctx, t: int) -> None:
        """Bring the state from last-column t-1 to last-column t."""
        ids = ctx.ids
        if t == 0:
            return
        x = ids[:, t]
        eq = ids[:, :t] == x[:, None]
        cols = torch.arange(t, device=ids.device)
        eq &= cols[None, :] >= ctx.start[:, None]          # never match padding
        eq &= (~self.isbrk[x])[:, None]                    # a breaker ends every match
        new = torch.ones((ids.shape[0], t), dtype=torch.int16, device=ids.device)
        if t > 1:
            new[:, 1:] = self.m[:, : t - 1] + 1
        new = torch.where(eq, new, torch.zeros_like(new)).clamp_(max=self.cap)
        self.m[:, :t] = new

    def matches(self, ctx: Ctx):
        """Returns (cand [B,t], n [B,t]) for the current step, or None."""
        t = ctx.cur - 1
        while self._t < t:
            self._t += 1
            self._advance(ctx, self._t)
        if t < 1:
            return None
        lo = ctx.lower(self.scope, self.rng)
        cols = torch.arange(t, device=ctx.ids.device)
        n = torch.minimum(self.m[:, :t].to(torch.int32),
                          (cols[None, :] - lo[:, None] + 1).to(torch.int32)).clamp_(min=0)
        cand = ctx.ids[:, 1: t + 1]
        return cand, n

    def penalties(self, ctx: Ctx) -> Optional[torch.Tensor]:
        """[B, V] non-negative penalty (for `hard`: 1.0 marks a blocked token)."""
        got = self.matches(ctx)
        if got is None:
            return None
        cand, n = got
        ok = n >= self.L
        if self.exempt and self.breaker_list:
            ok &= ~self.isbrk[cand]
        if not bool(ok.any()):
            return None
        if self.shape == "hard":
            f = ok.to(torch.float32)
        elif self.shape == "const":
            f = ok.to(torch.float32) * self.mult
        elif self.shape == "linear":
            f = ok.to(torch.float32) * self.mult * (n - self.L + 1).to(torch.float32)
        else:
            f = ok.to(torch.float32) * self.mult * torch.pow(
                torch.tensor(self.base, device=n.device, dtype=torch.float32),
                (n - self.L).clamp(min=0).to(torch.float32))
        pen = torch.zeros((ctx.B, ctx.vocab), dtype=torch.float32, device=cand.device)
        pen.scatter_reduce_(1, cand, f, reduce="amax", include_self=True)
        if self.collect:
            nn = torch.where(ok, n, torch.zeros_like(n)).to(torch.float32)
            self.tm["sm_active_steps"] += ok.any(1).float()
            self.tm["sm_pen_tokens"] += (pen > 0).sum(1).float()
            mx = nn.max(1).values
            self.tm["sm_max_match"] = torch.maximum(self.tm["sm_max_match"], mx)
            self.tm["sm_sum_match"] += mx
        return pen

    def __call__(self, ctx: Ctx, logits: torch.Tensor) -> torch.Tensor:
        pen = self.penalties(ctx)
        if pen is None:
            return logits
        if self.shape == "hard":
            return logits.masked_fill(pen > 0, NEG_INF)
        return logits - pen

    def telemetry(self):
        return dict(self.tm) if self.collect else {}


class YokedPlacebo(Proc):
    """
    Intervention-matched control. At every step it computes exactly the penalties
    DRY would apply (same steps, same number of tokens, same magnitudes) and then
    applies them to *other* tokens: random members of the current top-K that are
    not DRY targets. Timing and strength are identical to DRY; only the suffix
    information about *which* token to penalise is destroyed.
    """

    name = "placebo"

    def __init__(self, inner: SuffixMatch, top_k: int = 20, max_targets: int = 8, seed: int = 0):
        self.inner, self.top_k, self.max_targets, self.seed = inner, top_k, max_targets, seed
        self.gen: Optional[torch.Generator] = None

    def reset(self, ctx: Ctx) -> None:
        self.inner.reset(ctx)
        self.gen = torch.Generator(device=ctx.ids.device)
        self.gen.manual_seed(self.seed)

    def __call__(self, ctx: Ctx, logits: torch.Tensor) -> torch.Tensor:
        pen = self.inner.penalties(ctx)
        if pen is None:
            return logits
        vals, _ = pen.topk(self.max_targets, dim=1)                 # [B, k] penalties to hand out
        pool_logits = logits.masked_fill(pen > 0, NEG_INF)          # exclude the true targets
        _, pool = pool_logits.topk(self.top_k, dim=1)               # [B, K]
        r = torch.rand(pool.shape, generator=self.gen, device=pool.device)
        pick = pool.gather(1, r.argsort(dim=1)[:, : self.max_targets])
        return logits.scatter_add(1, pick, -vals)

    def telemetry(self):
        return self.inner.telemetry()


# --------------------------------------------------------------------------- #
#  Token-recurrence penalties                                                  #
# --------------------------------------------------------------------------- #
def _counts(ctx: Ctx, scope: str, rng: int) -> torch.Tensor:
    lo = ctx.lower(scope, rng)
    cols = torch.arange(ctx.cur, device=ctx.ids.device)
    w = (cols[None, :] >= lo[:, None]).to(torch.float32)
    c = torch.zeros((ctx.B, ctx.vocab), dtype=torch.float32, device=ctx.ids.device)
    c.scatter_add_(1, ctx.ids[:, : ctx.cur], w)
    return c


class RepetitionPenalty(Proc):
    """CTRL / transformers semantics: divide positive logits, multiply negative."""
    name = "rep"

    def __init__(self, penalty: float = 1.15, scope: str = "full", rng: int = 0):
        self.penalty, self.scope, self.rng = float(penalty), scope, int(rng)

    def __call__(self, ctx, logits):
        seen = _counts(ctx, self.scope, self.rng) > 0
        adj = torch.where(logits > 0, logits / self.penalty, logits * self.penalty)
        return torch.where(seen, adj, logits)


class PresencePenalty(Proc):
    name = "pres"

    def __init__(self, penalty: float = 0.5, scope: str = "full", rng: int = 0):
        self.penalty, self.scope, self.rng = float(penalty), scope, int(rng)

    def __call__(self, ctx, logits):
        return logits - self.penalty * (_counts(ctx, self.scope, self.rng) > 0).to(logits.dtype)


class FrequencyPenalty(Proc):
    name = "freq"

    def __init__(self, penalty: float = 0.5, scope: str = "full", rng: int = 0):
        self.penalty, self.scope, self.rng = float(penalty), scope, int(rng)

    def __call__(self, ctx, logits):
        return logits - self.penalty * _counts(ctx, self.scope, self.rng)


# --------------------------------------------------------------------------- #
#  Truncation / temperature                                                    #
# --------------------------------------------------------------------------- #
class Temperature(Proc):
    name = "temp"

    def __init__(self, t: float):
        self.t = float(t)

    def __call__(self, ctx, logits):
        return logits / self.t


class TopP(Proc):
    name = "top_p"

    def __init__(self, p: float):
        self.p = float(p)

    def __call__(self, ctx, logits):
        if self.p >= 1.0:
            return logits
        sl, si = logits.sort(dim=-1, descending=True)
        cp = sl.softmax(-1).cumsum(-1)
        remove = (cp - sl.softmax(-1)) >= self.p          # keep the token that crosses p
        remove[:, 0] = False
        return logits.masked_fill(remove.scatter(1, si, remove), NEG_INF)


class TopK(Proc):
    name = "top_k"

    def __init__(self, k: int):
        self.k = int(k)

    def __call__(self, ctx, logits):
        if self.k <= 0:
            return logits
        kth = logits.topk(self.k, dim=-1).values[:, -1:]
        return logits.masked_fill(logits < kth, NEG_INF)


class MinP(Proc):
    name = "min_p"

    def __init__(self, p: float):
        self.p = float(p)

    def __call__(self, ctx, logits):
        pr = logits.softmax(-1)
        return logits.masked_fill(pr < self.p * pr.max(-1, keepdim=True).values, NEG_INF)


class Typical(Proc):
    name = "typical"

    def __init__(self, mass: float = 0.9):
        self.mass = float(mass)

    def __call__(self, ctx, logits):
        logp = logits.log_softmax(-1)
        p = logp.exp()
        ent = -(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum(-1, keepdim=True)
        shifted = (-logp - ent).abs()
        ss, si = shifted.sort(dim=-1)
        cum = p.gather(-1, si).cumsum(-1)
        cutoff = (cum < self.mass).sum(-1, keepdim=True).clamp(min=1)
        rank = torch.arange(logits.shape[-1], device=logits.device).expand_as(logits)
        remove_sorted = rank > cutoff
        return logits.masked_fill(remove_sorted.scatter(1, si, remove_sorted), NEG_INF)


class Eta(Proc):
    name = "eta"

    def __init__(self, epsilon: float = 3e-4):
        self.eps = float(epsilon)

    def __call__(self, ctx, logits):
        logp = logits.log_softmax(-1)
        p = logp.exp()
        ent = -(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum(-1, keepdim=True)
        eta = torch.minimum(torch.full_like(ent, self.eps), math.sqrt(self.eps) * torch.exp(-ent))
        remove = p < eta
        remove.scatter_(1, logits.argmax(-1, keepdim=True), False)
        return logits.masked_fill(remove, NEG_INF)


# --------------------------------------------------------------------------- #
#  Sequence breakers                                                           #
# --------------------------------------------------------------------------- #
BREAKER_SEEDS: Dict[str, List[str]] = {
    "none": [],
    # the default shipped by text-generation-webui / llama.cpp / koboldcpp
    "default": ["\n", ":", '"', "*"],
    "newline": ["\n"],
    "expanded": ["\n", ":", '"', "*", "<", ">", "|", "[", "]", "#", "-", "`"],
    "sentence": ["\n", ":", '"', "*", ",", ".", ";", "!", "?"],
    "structure": ["\n", ":", '"', "*", "|", "#", "-", "`", "[", "]", "(", ")", "{", "}",
                  "<", ">", "/", "\\", "&", "=", "?", "_", "+", ".", ",", ";", "'", "@",
                  "$", "%", "\t"],
    "math": ["\n", ":", '"', "*", "=", "+", "-", "/", "\\", "{", "}", "[", "]", "$", "(",
             ")", ".", ",", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
}

_VOCAB_TEXT_CACHE: Dict[int, List[str]] = {}


def vocab_texts(tokenizer) -> List[str]:
    key = id(tokenizer)
    if key not in _VOCAB_TEXT_CACHE:
        n = len(tokenizer)
        _VOCAB_TEXT_CACHE[key] = tokenizer.batch_decode([[i] for i in range(n)],
                                                        skip_special_tokens=False)
    return _VOCAB_TEXT_CACHE[key]


def special_ids(tokenizer) -> List[int]:
    ids = set(int(i) for i in getattr(tokenizer, "all_special_ids", []) or [])
    try:
        for tid in tokenizer.get_added_vocab().values():
            ids.add(int(tid))
    except Exception:
        pass
    return sorted(ids)


def breaker_ids(tokenizer, name: str) -> List[int]:
    """
    Token ids for a named breaker set.

    `default`, `expanded`, ... use llama.cpp semantics: a token is a breaker if
    its text contains a breaker string anywhere (so ':\\n', '."' and '**' all
    count), plus the tokenizer's special / chat-template tokens.

    `ooba` reproduces text-generation-webui exactly: one token id per breaker
    string, namely the last token of encode('a' + s).
    """
    if name == "none":
        return []
    if name == "ooba":
        out = set()
        for s in BREAKER_SEEDS["default"]:
            enc = tokenizer.encode("a" + s, add_special_tokens=False)
            if enc:
                out.add(int(enc[-1]))
        return sorted(out)
    seeds = BREAKER_SEEDS[name]
    texts = vocab_texts(tokenizer)
    out = set(i for i, t in enumerate(texts) if any(s in t for s in seeds))
    out.update(special_ids(tokenizer))
    return sorted(out)


# --------------------------------------------------------------------------- #
#  Method specs                                                                #
# --------------------------------------------------------------------------- #
#  A method is a JSON-able dict:
#     {"label": "...", "procs": [ {"t": "suffix", ...}, ... ], "cd": {...}?}
#  Regime (temperature / top-p / greedy) is applied by the engine after the
#  method's processors.

def spec_key(spec: dict) -> str:
    core = {k: v for k, v in spec.items() if k != "label"}
    return json.dumps(core, sort_keys=True, separators=(",", ":"))


def none():
    return {"label": "none", "procs": []}


def dry(mult=0.8, base=1.75, L=2, brk="default", scope="full", shape="exp", rng=0, label=None,
        exempt=True):
    p = {"t": "suffix", "shape": shape, "mult": mult, "base": base, "L": L,
         "brk": brk, "scope": scope, "rng": rng}
    if not exempt:          # only for reproducing the submitted implementation
        p["exempt"] = False
    return {"label": label or f"dry[{shape},m={mult},b={base},L={L},{brk},{scope}]", "procs": [p]}


def ngram(n=4, scope="full", brk="none", label=None):
    p = {"t": "suffix", "shape": "hard", "mult": 0.0, "base": 1.0, "L": n - 1,
         "brk": brk, "scope": scope, "rng": 0}
    return {"label": label or f"ngram[n={n},{brk},{scope}]", "procs": [p]}


def rep(pen=1.15, scope="full", label=None):
    return {"label": label or f"rep[{pen},{scope}]",
            "procs": [{"t": "rep", "pen": pen, "scope": scope}]}


def pres(pen=0.5, scope="full", label=None):
    return {"label": label or f"pres[{pen},{scope}]",
            "procs": [{"t": "pres", "pen": pen, "scope": scope}]}


def freq(pen=0.5, scope="full", label=None):
    return {"label": label or f"freq[{pen},{scope}]",
            "procs": [{"t": "freq", "pen": pen, "scope": scope}]}


def placebo(mult=0.8, base=1.75, L=2, brk="default", scope="full", label=None):
    p = {"t": "placebo", "mult": mult, "base": base, "L": L, "brk": brk, "scope": scope}
    return {"label": label or "placebo", "procs": [p]}


def trunc(kind, value, label=None):
    return {"label": label or f"{kind}[{value}]", "procs": [{"t": kind, "v": value}]}


def cd(alpha=0.1, beta=0.5, label=None):
    return {"label": label or f"cd[a={alpha},b={beta}]", "procs": [],
            "cd": {"alpha": alpha, "beta": beta}}


def combine(*specs, label=None):
    procs, cdc = [], None
    for s in specs:
        procs += s["procs"]
        cdc = s.get("cd", cdc)
    out = {"label": label or "+".join(s["label"] for s in specs), "procs": procs}
    if cdc:
        out["cd"] = cdc
    return out


def build_procs(spec: dict, tokenizer, seed: int = 0, collect: bool = True) -> List[Proc]:
    out: List[Proc] = []
    for p in spec.get("procs", []):
        t = p["t"]
        if t == "suffix":
            out.append(SuffixMatch(shape=p["shape"], mult=p["mult"], base=p["base"], L=p["L"],
                                   breaker_ids=breaker_ids(tokenizer, p["brk"]),
                                   scope=p["scope"], rng=p.get("rng", 0), collect=collect,
                                   exempt_breaker_candidates=p.get("exempt", True)))
        elif t == "placebo":
            inner = SuffixMatch(shape="exp", mult=p["mult"], base=p["base"], L=p["L"],
                                breaker_ids=breaker_ids(tokenizer, p["brk"]),
                                scope=p["scope"], collect=collect)
            out.append(YokedPlacebo(inner, seed=seed))
        elif t == "rep":
            out.append(RepetitionPenalty(p["pen"], p.get("scope", "full")))
        elif t == "pres":
            out.append(PresencePenalty(p["pen"], p.get("scope", "full")))
        elif t == "freq":
            out.append(FrequencyPenalty(p["pen"], p.get("scope", "full")))
        elif t == "min_p":
            out.append(MinP(p["v"]))
        elif t == "top_p":
            out.append(TopP(p["v"]))
        elif t == "top_k":
            out.append(TopK(p["v"]))
        elif t == "typical":
            out.append(Typical(p["v"]))
        elif t == "eta":
            out.append(Eta(p["v"]))
        elif t == "temp":
            out.append(Temperature(p["v"]))
        else:
            raise ValueError(f"unknown processor type {t}")
    return out


# --------------------------------------------------------------------------- #
#  Pure-python reference implementations (test oracles only)                   #
# --------------------------------------------------------------------------- #
def reference_dry_penalties(input_ids: List[int], multiplier: float, base: float,
                            allowed_length: int, breakers: set, rng: int = 0) -> Dict[int, float]:
    """
    Line-for-line port of DRYLogitsProcessor.__call__ from text-generation-webui
    (modules/sampler_hijack.py), for a single row. Returns {token: penalty}.
    """
    if rng > 0:
        input_ids = input_ids[-rng:]
    out: Dict[int, float] = {}
    if not input_ids:
        return out
    last_token = input_ids[-1]
    if last_token in breakers:
        return out
    match_indices = [i for i, v in enumerate(input_ids[:-1]) if v == last_token]
    match_lengths: Dict[int, int] = {}
    for i in match_indices:
        next_token = input_ids[i + 1]
        if next_token in breakers:
            continue
        match_length = 1
        while match_length < 50:
            j = i - match_length
            if j < 0:
                break
            previous_token = input_ids[-(match_length + 1)]
            if input_ids[j] != previous_token:
                break
            if previous_token in breakers:
                break
            match_length += 1
        if next_token in match_lengths:
            match_lengths[next_token] = max(match_length, match_lengths[next_token])
        else:
            match_lengths[next_token] = match_length
    for token, match_length in match_lengths.items():
        if match_length >= allowed_length:
            out[token] = multiplier * base ** (match_length - allowed_length)
    return out
