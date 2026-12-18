"""
drybench.metrics -- loop and diversity metrics on token-id sequences.

SER@L, loop-free length and MMSL follow the definitions of the submission
(Appendix A) and are computed over prompt + generation: a generated position
counts if the L-gram ending there already occurred, non-overlapping, earlier in
the context. The `*_gen` variants restrict the earlier occurrence to generated
text, i.e. they measure self-repetition only.

`loop_frac` / `has_loop` / `stuck` are deliberately independent of DRY's own
objective: they detect *periodic runs*, a block of p tokens repeated at least
three times back to back (and at least `min_run` tokens long), which is what a
reader perceives as a degenerate loop.
"""

from __future__ import annotations

import zlib
from collections import Counter
from typing import Dict, Sequence

import numpy as np


def ser(gen: Sequence[int], prompt: Sequence[int], L: int = 4) -> float:
    if not gen:
        return 0.0
    full = list(prompt) + list(gen)
    plen = len(prompt)
    first_end: Dict[tuple, int] = {}
    hits = 0
    for pos in range(L - 1, len(full)):
        gram = tuple(full[pos - L + 1: pos + 1])
        e = first_end.get(gram)
        if e is None:
            first_end[gram] = pos
        elif pos >= plen and e <= pos - L:
            hits += 1
    return hits / len(gen)


def loop_free_length(gen: Sequence[int], prompt: Sequence[int], L: int = 4) -> int:
    full = list(prompt) + list(gen)
    plen = len(prompt)
    first_end: Dict[tuple, int] = {}
    for pos in range(L - 1, len(full)):
        gram = tuple(full[pos - L + 1: pos + 1])
        e = first_end.get(gram)
        if e is None:
            first_end[gram] = pos
        elif pos >= plen and e <= pos - L:
            return pos - plen
    return len(gen)


def _has_match(full, plen, L) -> bool:
    first_end: Dict[tuple, int] = {}
    for pos in range(L - 1, len(full)):
        gram = tuple(full[pos - L + 1: pos + 1])
        e = first_end.get(gram)
        if e is None:
            first_end[gram] = pos
        elif pos >= plen and e <= pos - L:
            return True
    return False


def mmsl(gen: Sequence[int], prompt: Sequence[int], cap: int = 256) -> int:
    """Maximum matched suffix length (monotone in L, so binary search)."""
    full = list(prompt) + list(gen)
    plen = len(prompt)
    lo, hi = 0, min(cap, len(gen))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _has_match(full, plen, mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def rep_n(ids: Sequence[int], n: int) -> float:
    if len(ids) < n:
        return 0.0
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    c = Counter(grams)
    return sum(v - 1 for v in c.values() if v > 1) / len(grams)


def distinct_n(ids: Sequence[int], n: int) -> float:
    if len(ids) < n:
        return 1.0
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams)


def periodic_runs(gen: Sequence[int], max_period: int = 256, min_run: int = 12):
    """
    Boolean mask over generated tokens: True where the token lies in a periodic
    run, i.e. a stretch with x[j] == x[j-p] for at least max(2p, min_run)
    consecutive j (block of p tokens occurring three or more times in a row).
    """
    x = np.asarray(gen, dtype=np.int64)
    n = len(x)
    mask = np.zeros(n, dtype=bool)
    for p in range(1, min(max_period, n // 3) + 1):
        eq = x[p:] == x[:-p]
        if not eq.any():
            continue
        need = max(2 * p, min_run)
        d = np.diff(np.concatenate(([0], eq.view(np.int8), [0])))
        starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        for s, e in zip(starts, ends):
            if e - s >= need:
                mask[s: e + p] = True          # include the first copy of the block
    return mask


def loop_stats(gen: Sequence[int], hit_eos: bool, max_new: int) -> Dict[str, float]:
    if len(gen) == 0:
        return {"loop_frac": 0.0, "has_loop": 0, "stuck": 0}
    m = periodic_runs(gen)
    truncated = (not hit_eos) and len(gen) >= max_new - 1
    return {"loop_frac": float(m.mean()), "has_loop": int(m.any()),
            "stuck": int(truncated and bool(m[-8:].any()))}


def compression_ratio(text: str) -> float:
    if not text:
        return 1.0
    raw = text.encode("utf-8")
    return len(zlib.compress(raw)) / len(raw)


def all_metrics(gen: Sequence[int], prompt: Sequence[int], text: str, hit_eos: bool,
                max_new: int) -> Dict[str, float]:
    m = {
        "gen_len": len(gen),
        "ser4": ser(gen, prompt, 4), "ser8": ser(gen, prompt, 8), "ser16": ser(gen, prompt, 16),
        "ser4_gen": ser(gen, [], 4), "ser8_gen": ser(gen, [], 8),
        "lfl": loop_free_length(gen, prompt, 4),
        "mmsl": mmsl(gen, prompt), "mmsl_gen": mmsl(gen, []),
        "rep4": rep_n(gen, 4), "rep8": rep_n(gen, 8),
        "d1": distinct_n(gen, 1), "d4": distinct_n(gen, 4),
        "cr": compression_ratio(text),
        "truncated": int((not hit_eos) and len(gen) >= max_new - 1),
    }
    m.update(loop_stats(gen, hit_eos, max_new))
    return m
