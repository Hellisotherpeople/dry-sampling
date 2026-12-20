"""Fast CPU smoke tests for drybench."""

from __future__ import annotations

import torch

from drybench import metrics, samplers as S
from drybench.samplers import Ctx, SuffixMatch, reference_dry_penalties
from drybench.test_equivalence import test_dry as _run_dry_equivalence


def test_sampler_spec_builders():
    spec_default = S.dry(mult=0.8, base=1.75, L=2, brk="default", scope="full")
    spec_gen = S.dry(mult=0.8, base=1.75, L=4, brk="default", scope="gen")
    spec_ngram = S.ngram(4, scope="gen")
    assert spec_default["procs"][0]["t"] == "suffix"
    assert spec_gen["procs"][0]["scope"] == "gen"
    assert spec_ngram["procs"][0]["shape"] == "hard"


def test_suffix_match_penalizes_repeated_continuation():
    # Context: [1, 2, 3, 4, 1, 2] -> suffix [1, 2] (length 2) was followed by token 3
    ids = torch.tensor([[1, 2, 3, 4, 1, 2]], dtype=torch.long)
    ctx = Ctx(ids=ids, cur=6, start=torch.tensor([0]), gen_start=0, vocab=10)
    proc = SuffixMatch(shape="exp", mult=0.8, base=1.75, L=2, breaker_ids=[], scope="full")
    proc.reset(ctx)

    logits = torch.zeros((1, 10), dtype=torch.float32)
    out = proc(ctx, logits.clone())
    assert out[0, 3].item() < 0.0
    assert out[0, 5].item() == 0.0

    ref = reference_dry_penalties(
        [1, 2, 3, 4, 1, 2],
        multiplier=0.8,
        base=1.75,
        allowed_length=2,
        breakers=set(),
        rng=0,
    )
    assert abs(ref[3] - (-out[0, 3].item())) < 1e-5


def test_dry_equivalence_cpu_subset():
    _run_dry_equivalence("cpu", trials=3)


def test_loop_metrics():
    prompt = [10, 11, 12]
    unique_gen = [1, 2, 3, 4, 5, 6, 7, 8]
    loopy_gen = [1, 2, 3, 4] * 4

    assert metrics.ser(unique_gen, prompt, L=4) == 0.0
    assert metrics.ser(loopy_gen, prompt, L=4) > 0.5
    assert metrics.loop_free_length(unique_gen, prompt, L=4) == len(unique_gen)
    assert metrics.loop_free_length(loopy_gen, prompt, L=4) < len(loopy_gen)
    assert metrics.mmsl(loopy_gen, prompt) >= 4
    assert metrics.rep_n(loopy_gen, 2) > metrics.rep_n(unique_gen, 2)
    assert metrics.distinct_n(unique_gen, 2) == 1.0
