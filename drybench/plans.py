"""
drybench.plans -- the experiment grid, written out as plan files.

    python -m drybench.plans <outdir>

Spec sets
---------
SWEEP   every method family with a strength sweep (loop suite, regime A)
CORE    the operating points used for cross-regime / capability comparisons
CAP     CORE plus the nearest-neighbour grid, for the capability suites
BIG     the reduced set run on the 70B / 120B models
"""

from __future__ import annotations

import json
import os
import sys

from . import samplers as S

SEEDS = [7, 42, 123]


def uniq(specs):
    seen, out = set(), []
    for s in specs:
        k = S.spec_key(s)
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


# ---- DRY and its nearest neighbours ---------------------------------------- #
DRY = S.dry(label="DRY")
DRY_GEN = S.dry(scope="gen", label="DRY (gen-only)")
DRY_NOBRK = S.dry(brk="none", label="DRY, no breakers")
NG4 = S.ngram(4, label="n-gram block n=4 (prompt+gen)")
NG4_GEN = S.ngram(4, scope="gen", label="n-gram block n=4 (gen-only)")
NG4_BRK = S.ngram(4, brk="default", label="n-gram block n=4 + breakers")
NG4_BRK_GEN = S.ngram(4, brk="default", scope="gen", label="n-gram block n=4 + breakers (gen-only)")
# the submitted code penalised only matches *longer* than L, i.e. upstream DRY at
# allowed_length=3 with multiplier 0.8*1.75
DRY_SUBMITTED = S.dry(mult=1.4, L=3, label="DRY (submitted-code setting)")


def dry_family():
    out = [DRY]
    out += [S.dry(mult=m) for m in (0.2, 0.4, 1.6, 3.2, 6.4)]
    out += [S.dry(base=b) for b in (1.25, 2.5)]
    out += [S.dry(L=L) for L in (1, 3, 4, 6)]
    out += [S.dry(brk=b) for b in ("none", "ooba", "newline", "expanded", "sentence", "structure", "math")]
    out += [S.dry(scope="gen", mult=m) for m in (0.8, 1.6, 3.2)]
    out += [S.dry(brk="none", mult=1.6), DRY_SUBMITTED]
    # soft fixed-n: constant penalty, no growth with match length
    out += [S.dry(shape="const", L=2, mult=m) for m in (0.8, 2.0, 4.0)]
    out += [S.dry(shape="const", L=3, mult=m, brk=b) for m in (1.0, 2.0, 4.0, 8.0)
            for b in ("default", "none")]
    out += [S.dry(shape="linear", mult=m) for m in (0.8, 1.6)]
    # hard blocking
    out += [S.ngram(n, scope=sc) for n in (3, 4, 5, 6, 8, 12) for sc in ("full", "gen")]
    out += [S.ngram(n, scope=sc, brk="default") for n in (3, 4, 6) for sc in ("full", "gen")]
    return out


def token_family():
    out = [S.rep(p) for p in (1.05, 1.1, 1.15, 1.2, 1.3, 1.5)]
    out += [S.rep(p, scope="gen") for p in (1.1, 1.2, 1.3)]
    out += [S.pres(p) for p in (0.25, 0.5, 1.0, 2.0)]
    out += [S.pres(p, scope="gen") for p in (0.5, 1.5)]
    out += [S.freq(p) for p in (0.1, 0.25, 0.5, 1.0)]
    out += [S.freq(p, scope="gen") for p in (0.25, 0.5, 1.0)]
    return out


def sampler_family():
    return [S.trunc("min_p", 0.05), S.trunc("min_p", 0.1), S.trunc("typical", 0.9),
            S.trunc("eta", 3e-4), S.trunc("top_p", 0.9), S.trunc("temp", 0.7),
            S.trunc("temp", 1.3)]


def cd_family():
    return [S.cd(a, b) for a in (0.1, 0.01) for b in (0.1, 0.5, 1.0)]


def stacks():
    return [S.combine(DRY, S.rep(1.05), label="DRY + rep 1.05"),
            S.combine(DRY, S.trunc("min_p", 0.1), label="DRY + min-p 0.1"),
            S.combine(DRY, S.trunc("temp", 0.7), label="DRY + temp 0.7"),
            S.combine(DRY, S.trunc("top_p", 0.9), label="DRY + top-p 0.9"),
            S.combine(DRY, S.trunc("temp", 0.7), S.trunc("top_p", 0.9), label="DRY + temp 0.7 + top-p 0.9"),
            S.combine(S.trunc("temp", 0.7), S.trunc("top_p", 0.9), label="temp 0.7 + top-p 0.9"),
            S.combine(DRY, S.rep(1.05), S.trunc("temp", 0.7), S.trunc("top_p", 0.9),
                      label="DRY + rep 1.05 + temp 0.7 + top-p 0.9")]


SWEEP = uniq([S.none()] + dry_family() + token_family() + sampler_family()
             + [S.placebo()] + cd_family() + stacks())

CORE = uniq([S.none(), DRY, DRY_GEN, DRY_NOBRK, S.dry(mult=1.6), S.dry(mult=3.2),
             S.dry(shape="const", L=3, mult=4.0), S.dry(shape="const", L=3, mult=4.0, brk="none"),
             NG4, NG4_GEN, NG4_BRK, NG4_BRK_GEN, S.ngram(8), S.ngram(8, scope="gen"),
             S.rep(1.05), S.rep(1.1), S.rep(1.15), S.rep(1.2), S.rep(1.3),
             S.pres(0.5), S.pres(1.0), S.freq(0.25), S.freq(0.5), S.freq(0.5, scope="gen"),
             S.rep(1.2, scope="gen"), S.trunc("min_p", 0.1), S.placebo(), S.cd(0.1, 0.5),
             S.combine(DRY, S.rep(1.05), label="DRY + rep 1.05")])

CAP = uniq(CORE + [S.dry(mult=0.4), S.dry(scope="gen", mult=1.6), S.dry(brk="math"),
                   S.dry(brk="structure"), S.dry(brk="ooba"), DRY_SUBMITTED,
                   S.dry(shape="const", L=3, mult=2.0), S.dry(shape="linear", mult=0.8),
                   S.ngram(3), S.ngram(3, scope="gen"), S.ngram(6), S.ngram(6, scope="gen"),
                   S.ngram(12), S.ngram(12, scope="gen"), S.ngram(6, brk="default", scope="gen"),
                   S.freq(0.1), S.freq(1.0), S.pres(0.25), S.rep(1.5)])

BIG = uniq([S.none(), DRY, DRY_GEN, DRY_NOBRK, S.dry(mult=1.6),
            S.dry(shape="const", L=3, mult=4.0),
            NG4, NG4_GEN, NG4_BRK_GEN, S.ngram(8, scope="gen"),
            S.rep(1.1), S.rep(1.2), S.pres(0.5), S.freq(0.5), S.placebo()])

BIG_CAP = uniq([S.none(), DRY, DRY_GEN, NG4, NG4_GEN, NG4_BRK_GEN, S.ngram(8, scope="gen"),
                S.rep(1.1), S.rep(1.2), S.freq(0.5), S.dry(shape="const", L=3, mult=4.0)])


BRK_SPECS = uniq([S.none()] + [S.dry(brk=b, label=f"DRY breakers={b}") for b in
                              ("none", "newline", "ooba", "default", "expanded", "sentence",
                               "structure", "math")]
                 + [NG4, NG4_GEN, NG4_BRK_GEN])

MAUVE_SPECS = uniq([S.none(), DRY, S.dry(mult=1.6), DRY_NOBRK, NG4, NG4_GEN, S.rep(1.1),
                    S.rep(1.2), S.pres(0.5), S.freq(0.5), S.trunc("top_p", 0.9),
                    S.trunc("min_p", 0.1), S.placebo()])

# the implementation used for the submission: breaker tokens not exempt as candidates,
# one token id per breaker string, penalty only for matches longer than L
DRY_ORIG = S.dry(mult=1.4, L=3, brk="ooba", exempt=False, label="DRY (submitted implementation)")
CD_BEST = S.cd(0.01, 1.0)
DRY_CD = S.combine(DRY, S.cd(0.01, 1.0), label="DRY + CD")
# long-window hard blocking with breakers: the strongest hard relative of DRY
EXTRA = [CD_BEST, DRY_CD, S.ngram(8, scope="gen", brk="default"), S.ngram(8, scope="full", brk="default"),
         S.ngram(12, scope="gen", brk="default")]

FACTORIAL = uniq(
    [S.ngram(4, scope=sc, brk=b) for b in ("none", "default") for sc in ("full", "gen")]
    + [S.dry(shape="const", L=3, mult=4.0, brk=b, scope=sc) for b in ("none", "default") for sc in ("full", "gen")]
    + [S.dry(mult=1.4, L=3, brk=b, scope=sc) for b in ("none", "default") for sc in ("full", "gen")])

SHAPES = uniq(
    [S.dry(shape="const", L=3, mult=m, brk=b) for m in (1.0, 2.0, 4.0, 8.0, 16.0) for b in ("default", "none")]
    + [S.dry(shape="linear", L=3, mult=m) for m in (0.5, 1.0, 2.0, 4.0)]
    + [S.dry(L=3, mult=m, brk=b) for m in (0.35, 0.7, 1.4, 2.8, 5.6) for b in ("default", "none")])

# long-form generation with more seeds, for the methods tabulated in the paper
LF_MORE = uniq([S.none(), S.placebo(), DRY, S.dry(mult=1.6), DRY_GEN, S.dry(shape="const", L=3, mult=4.0),
                S.rep(1.1), S.rep(1.15), S.rep(1.2), S.freq(0.25), S.freq(0.5), S.pres(1.0),
                NG4_GEN, S.ngram(8, scope="gen")])
LF_SEEDS = [7, 42, 123, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]

# DRY at long thresholds, matched to no-repeat 5/8/12-gram blocking (a match of n-1 tokens),
# and long-window blocking with breakers on both scopes
THRESH = uniq([S.dry(L=L, scope=sc) for L in (4, 7, 11) for sc in ("gen", "full")]
              + [S.ngram(12, scope="full", brk="default"), S.ngram(8, scope="gen", brk="default"),
                 S.ngram(12, scope="gen", brk="default"), S.ngram(12, scope="gen")])

# few-shot completion-format MMLU: does prompt-inclusive blocking forbid the answer?
RAW_SPECS = uniq([S.none(), DRY, DRY_GEN, DRY_NOBRK, NG4, NG4_GEN, NG4_BRK, NG4_BRK_GEN,
                  S.ngram(3), S.ngram(3, scope="gen"), S.ngram(8), S.ngram(8, scope="gen"),
                  S.dry(shape="const", L=3, mult=4.0), S.rep(1.1), S.rep(1.2), S.freq(0.5), S.pres(0.5)])

# does a longer allowed length (and the linear shape) still prevent loops in long generations?
LF_T = uniq([S.dry(L=4), S.dry(L=4, scope="gen"), S.dry(L=7), S.dry(shape="linear", L=3, mult=1.0)])

JUDGE_SPECS = uniq([S.none(), DRY, NG4, NG4_GEN, S.rep(1.15), S.freq(0.5), S.pres(0.5)])


def unit(tag, task, regime, specs, seeds=SEEDS, **kw):
    u = {"tag": tag, "task": task, "regime": regime, "seeds": seeds, "specs": specs}
    u.update(kw)
    return u


def cap_units(specs, tag="cap", regimes=("G",), mmlu_n=2000, cot_n=1000, gsm_n=0):
    out = []
    for rg in regimes:
        out += [unit(tag, "gsm8k", rg, specs, seeds=[7], task_args={"n": gsm_n}),
                unit(tag, "struct", rg, specs, seeds=[7]),
                unit(tag, "mmlu_cot", rg, specs, seeds=[7], task_args={"n": cot_n})]
    return out


PLANS = {
    # 1. full sweep on the loop suite, regime A (the submission's regime)
    "loopA": {"units": [unit("sweep", "loop", "A", SWEEP)]},
    # 2. core methods under the other regimes + attack prompts
    "loopBG": {"units": [unit("core", "loop", "B", CORE), unit("core", "loop", "G", CORE),
                         unit("core", "loop", "C", CORE),
                         unit("core", "attack", "A", CORE), unit("core", "attack", "G", CORE)]},
    # 3. capability and necessary-repetition suites
    "capG": {"units": cap_units(CAP, regimes=("G",))},
    "capA": {"units": cap_units(CORE, regimes=("A",))},
    # 4. large models
    "big_loop": {"units": [unit("big", "loop", "A", BIG), unit("big", "loop", "G", BIG)]},
    "big_cap": {"units": cap_units(BIG_CAP, tag="bigcap", regimes=("G",), mmlu_n=1000, cot_n=500)},
    # 5. long-form generation
    "longform": {"units": [unit("long", "longform", rg, CORE, seeds=[7, 42, 123, 1, 2])
                           for rg in ("A", "B", "G")]},
    "mmlu_raw_big": {"units": [unit("cap", "mmlu_raw", "G",
                                    uniq([S.none(), DRY, DRY_NOBRK, NG4, NG4_GEN, S.ngram(3), S.rep(1.2)]),
                                    seeds=[7], task_args={"n": 500})]},
    "webtextB": {"units": [unit("mauve", "webtext", "B",
                                uniq([S.none(), DRY, S.dry(mult=1.6), DRY_NOBRK, NG4, NG4_GEN, S.rep(1.1),
                                      S.rep(1.2), S.pres(0.5), S.freq(0.5), S.placebo()]),
                                seeds=[7], task_args={"n": 2000})]},
    # DRY at allowed length 4 on the large models (necessary repetition, planted loops, loop suite)
    "thresh_big": {"units": [unit("bigcap", "struct", "G", [S.dry(L=4), S.dry(L=4, scope="gen")], seeds=[7]),
                             unit("core", "attack", "G", [S.dry(L=4), S.dry(L=4, scope="gen")]),
                             unit("core", "attack", "A", [S.dry(L=4), S.dry(L=4, scope="gen")]),
                             unit("big", "loop", "A", [S.dry(L=4), S.dry(L=4, scope="gen")])]},
    "lf_thresh": {"units": [unit("long", "longform", "B", LF_T, seeds=LF_SEEDS)]},
    "mmlu_raw": {"units": [unit("cap", "mmlu_raw", "G", RAW_SPECS, seeds=[7], task_args={"n": 2000})]},
    "thresh": {"units": [unit("sweep", "loop", "A", THRESH),
                         unit("core", "attack", "G", THRESH), unit("core", "attack", "A", THRESH),
                         unit("cap", "gsm8k", "G", THRESH, seeds=[7], task_args={"n": 0}),
                         unit("cap", "struct", "G", THRESH, seeds=[7])]},
    "longform_more": {"units": [unit("long", "longform", "B", LF_MORE, seeds=LF_SEEDS)]},
    "big_longform": {"units": [unit("long", "longform", "B", BIG, seeds=[7, 42, 123]),
                               unit("long", "longform", "G", BIG, seeds=[7])]},
    # 6. breadth: other model families at the reduced grid
    "breadth": {"units": [unit("big", "loop", "A", BIG), unit("big", "loop", "G", BIG)]
                + cap_units(BIG_CAP, tag="bigcap", regimes=("G",), mmlu_n=1000, cot_n=500)},
    # 7. breaker analysis with per-step traces
    "trace": {"units": [unit("trace", "struct", "G", BRK_SPECS, seeds=[7]),
                        unit("trace", "loop", "G", BRK_SPECS, seeds=[7],
                             families=["structured_formatting", "necessary_repetition",
                                       "exact_copy_quote", "stress_dialogue", "long_chat"]),
                        unit("trace", "loop", "A", BRK_SPECS, seeds=[7])]},
    # 8. human-text continuation for MAUVE, and MT-Bench for the judged study
    "webtext": {"units": [unit("mauve", "webtext", "A", MAUVE_SPECS, seeds=[7],
                               task_args={"n": 2000})]},
    "mtbench": {"units": [unit("mt", "mtbench", "B", JUDGE_SPECS, seeds=[7])]},
    # 9. dev-selected contrastive decoding on the capability suites, and stacked with DRY
    "extra": {"units": [unit("sweep", "loop", "A", EXTRA + [DRY_ORIG]),
                        unit("core", "attack", "G", EXTRA), unit("core", "attack", "A", EXTRA),
                        unit("cap", "gsm8k", "G", EXTRA, seeds=[7], task_args={"n": 0}),
                        unit("cap", "struct", "G", EXTRA, seeds=[7])]},
    # 10. capability under the common deployment regime (T=0.7, top-p=0.9)
    "capB": {"units": [unit("cap", "gsm8k", "B", CORE, seeds=[7], task_args={"n": 0}),
                       unit("cap", "struct", "B", CORE, seeds=[7])]},
    # 12. planted-loop prompts for the rest of the capability grid (frontier curves)
    "attack2": {"units": [unit("core", "attack", "G", [x for x in CAP + [S.dry(mult=6.4), S.freq(0.1),
                                                              S.rep(1.5)] ]),
                          unit("core", "attack", "A", CAP)]},
    "big_attack": {"units": [unit("core", "attack", "G", uniq(BIG + BIG_CAP + [S.rep(1.3), S.dry(mult=3.2)])),
                             unit("core", "attack", "A", uniq(BIG + BIG_CAP + [S.rep(1.3), S.dry(mult=3.2)]))]},
    # 13. the full 3 x 2 x 2 factorial at a common threshold (L = 3, i.e. 4-grams):
    #     penalty shape {hard, constant, exponential} x breakers {none, default} x scope {P+G, G}
    "ablate": {"units": [unit("sweep", "loop", "A", FACTORIAL),
                         unit("core", "loop", "G", FACTORIAL),
                         unit("core", "attack", "G", FACTORIAL), unit("core", "attack", "A", FACTORIAL),
                         unit("cap", "gsm8k", "G", FACTORIAL, seeds=[7], task_args={"n": 0}),
                         unit("cap", "struct", "G", FACTORIAL, seeds=[7]),
                         unit("cap", "mmlu_cot", "G", FACTORIAL, seeds=[7], task_args={"n": 1000})]},
    # 14. penalty-shape strength sweeps at a common threshold, on every axis
    "shape": {"units": [unit("sweep", "loop", "A", SHAPES),
                        unit("core", "loop", "G", SHAPES),
                        unit("core", "attack", "G", SHAPES), unit("core", "attack", "A", SHAPES),
                        unit("cap", "gsm8k", "G", SHAPES, seeds=[7], task_args={"n": 0}),
                        unit("cap", "struct", "G", SHAPES, seeds=[7])]},
    # 13b. the same factorial for models whose capability runs use the reduced ("bigcap") grid,
    #      so cells that already exist there are not generated twice
    "ablate_b": {"units": [unit("sweep", "loop", "A", FACTORIAL),
                           unit("core", "loop", "G", FACTORIAL),
                           unit("core", "attack", "G", FACTORIAL), unit("core", "attack", "A", FACTORIAL),
                           unit("bigcap", "gsm8k", "G", FACTORIAL, seeds=[7], task_args={"n": 0}),
                           unit("bigcap", "struct", "G", FACTORIAL, seeds=[7]),
                           unit("bigcap", "mmlu_cot", "G", FACTORIAL, seeds=[7], task_args={"n": 500})]},
    # 11. five-shot MMLU with a letter-only instruction
    "mmlu5": {"units": [unit("cap", "mmlu5", "G", CAP, seeds=[7], task_args={"n": 2000})]},
    "big_mmlu5": {"units": [unit("bigcap", "mmlu5", "G", BIG_CAP, seeds=[7], task_args={"n": 1000})]},
    "big_capB": {"units": [unit("bigcap", "gsm8k", "B", BIG_CAP, seeds=[7], task_args={"n": 0}),
                           unit("bigcap", "struct", "B", BIG_CAP, seeds=[7])]},
}

if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, plan in PLANS.items():
        with open(os.path.join(out, f"{name}.json"), "w") as f:
            json.dump(plan, f)
        n = sum(len(u["specs"]) for u in plan["units"])
        print(f"{name}: {len(plan['units'])} units, {n} (unit, spec) cells")
    print(f"SWEEP={len(SWEEP)} CORE={len(CORE)} CAP={len(CAP)} BIG={len(BIG)} BIG_CAP={len(BIG_CAP)}")
