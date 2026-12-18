"""
Equivalence tests: the vectorised processors against upstream references.

    python -m drybench.test_equivalence

1. SuffixMatch(shape=exp)  ==  text-generation-webui DRYLogitsProcessor (ported
   line-for-line in samplers.reference_dry_penalties), for full / gen scope and
   with a range limit, on left-padded batches.
2. SuffixMatch(shape=hard, breakers=none, L=n-1)  ==  transformers
   NoRepeatNGramLogitsProcessor(n).
3. RepetitionPenalty / TopP / MinP / Typical / Eta  ==  their transformers
   counterparts.
"""

from __future__ import annotations

import random

import torch

from .samplers import (Ctx, Eta, MinP, RepetitionPenalty, SuffixMatch, TopP, Typical,
                       reference_dry_penalties)


def make_batch(rng, B, V, tmin, tmax, steps, dev, loopy=True):
    """Random left-padded prompts, then `steps` extra tokens appended one by one."""
    seqs = []
    for _ in range(B):
        n = rng.randint(tmin, tmax)
        s = [rng.randrange(1, V) for _ in range(n)]
        if loopy:                                   # plant repeats so matches are long
            for _ in range(rng.randint(0, 4)):
                a = rng.randrange(0, n)
                ln = rng.randint(2, 30)
                b = rng.randrange(0, n)
                seg = s[a: a + ln]
                s[b: b + len(seg)] = seg
            s = s[:n]
        seqs.append(s)
    T0 = max(len(s) for s in seqs)
    PAD = 0
    ids = torch.full((B, T0 + steps), PAD, dtype=torch.long, device=dev)
    for b, s in enumerate(seqs):
        ids[b, T0 - len(s): T0] = torch.tensor(s, device=dev)
    start = torch.tensor([T0 - len(s) for s in seqs], device=dev)
    return ids, start, T0, seqs


def test_dry(dev, trials=40):
    rng = random.Random(0)
    worst = 0.0
    ncmp = 0
    for trial in range(trials):
        V = rng.choice([8, 20, 60])
        B, steps = 6, 40
        ids, start, T0, seqs = make_batch(rng, B, V, 5, 120, steps, dev)
        brk = set(rng.sample(range(1, V), rng.randint(0, max(1, V // 6))))
        mult, base, L = rng.choice([0.8, 1.5]), rng.choice([1.75, 1.2, 1.0]), rng.choice([1, 2, 3, 4])
        scope = rng.choice(["full", "gen"])
        rg = rng.choice([0, 0, 16, 64])
        proc = SuffixMatch("exp", mult, base, L, sorted(brk), scope=scope, rng=rg)
        ctx = Ctx(ids=ids, cur=T0, start=start, gen_start=T0, vocab=V)
        proc.reset(ctx)
        for step in range(steps):
            pen = proc.penalties(ctx)
            for b in range(B):
                row = ids[b, int(start[b]): ctx.cur].tolist()
                if scope == "gen":
                    row = ids[b, T0: ctx.cur].tolist()
                ref = reference_dry_penalties(row, mult, base, L, brk, rg)
                got = {}
                if pen is not None:
                    nz = torch.nonzero(pen[b]).flatten().tolist()
                    got = {v: float(pen[b, v]) for v in nz}
                assert set(ref) == set(got), (trial, step, b, ref, got)
                for v in ref:
                    worst = max(worst, abs(ref[v] - got[v]) / max(1.0, abs(ref[v])))
                    ncmp += 1
            # append a token: half the time continue an earlier span (to build long loops)
            for b in range(B):
                row = ids[b, int(start[b]): ctx.cur].tolist()
                if rng.random() < 0.6 and len(row) > 3:
                    last = row[-1]
                    pos = [i for i, v in enumerate(row[:-1]) if v == last]
                    tokn = row[rng.choice(pos) + 1] if pos else rng.randrange(1, V)
                else:
                    tokn = rng.randrange(1, V)
                ids[b, ctx.cur] = tokn
            ctx.cur += 1
    assert worst < 1e-5, worst
    print(f"[PASS] SuffixMatch(exp) == text-generation-webui DRY "
          f"({ncmp} penalised (row, step, token) cells, max rel. diff {worst:.1e})")


def test_ngram(dev, trials=30):
    from transformers import NoRepeatNGramLogitsProcessor
    rng = random.Random(1)
    ncmp = 0
    for trial in range(trials):
        V, B, steps = rng.choice([6, 15]), 5, 30
        n = rng.choice([2, 3, 4, 5])
        # no padding here: the HF processor has no notion of pad tokens
        ids, start, T0, _ = make_batch(rng, B, V, 40, 40, steps, dev, loopy=True)
        proc = SuffixMatch("hard", 0.0, 1.0, n - 1, [], scope="full")
        ctx = Ctx(ids=ids, cur=T0, start=start, gen_start=T0, vocab=V)
        proc.reset(ctx)
        hf = NoRepeatNGramLogitsProcessor(n)
        for step in range(steps):
            z = torch.zeros((B, V), device=dev)
            mine = torch.isinf(proc(ctx, z.clone()))
            ref = torch.isinf(hf(ids[:, : ctx.cur], z.clone()))
            assert bool((mine == ref).all()), (trial, step)
            ncmp += B
            ids[:, ctx.cur] = torch.tensor([rng.randrange(1, V) for _ in range(B)], device=dev)
            ctx.cur += 1
    print(f"[PASS] SuffixMatch(hard, no breakers, L=n-1) == transformers "
          f"NoRepeatNGramLogitsProcessor ({ncmp} rows)")


def test_token_level(dev):
    from transformers import (EtaLogitsWarper, MinPLogitsWarper, RepetitionPenaltyLogitsProcessor,
                              TopPLogitsWarper, TypicalLogitsWarper)
    g = torch.Generator(device="cpu").manual_seed(0)
    B, V, T = 8, 500, 60
    ids = torch.randint(1, V, (B, T), generator=g).to(dev)
    start = torch.zeros(B, dtype=torch.long, device=dev)
    ctx = Ctx(ids=ids, cur=T, start=start, gen_start=T // 2, vocab=V)
    z = (torch.randn((B, V), generator=g) * 3).to(dev)

    def same(a, b, name):
        fa, fb = torch.isfinite(a), torch.isfinite(b)
        assert bool((fa == fb).all()), name
        assert float((a[fa] - b[fb]).abs().max()) < 1e-5, name
        print(f"[PASS] {name} == transformers")

    same(RepetitionPenalty(1.3)(ctx, z.clone()),
         RepetitionPenaltyLogitsProcessor(1.3)(ids, z.clone()), "RepetitionPenalty")
    same(TopP(0.9)(ctx, z.clone()), TopPLogitsWarper(0.9)(ids, z.clone()), "TopP")
    same(MinP(0.1)(ctx, z.clone()), MinPLogitsWarper(0.1)(ids, z.clone()), "MinP")
    same(Typical(0.9)(ctx, z.clone()), TypicalLogitsWarper(0.9)(ids, z.clone()), "Typical")
    same(Eta(3e-4)(ctx, z.clone()), EtaLogitsWarper(3e-4, device=str(dev))(ids, z.clone()), "Eta")


if __name__ == "__main__":
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    test_dry(dev)
    test_ngram(dev)
    test_token_level(dev)
    print("ALL EQUIVALENCE TESTS PASSED")
