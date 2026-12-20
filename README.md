# DRY Sampling (`drybench`)

Official evaluation benchmark, reference-verified implementation, and analysis pipeline for:

> **Don't Repeat Yourself: Stopping Verbatim Loops at Sampling Time**
> Philipp Emanuel Weidmann\*, Allen G. Roush\*, Judah Goldfeder, Sanjay Basu, Ravid Shwartz-Ziv
> [arXiv:2608.22761](https://arxiv.org/abs/2608.22761)

Every table, figure, and in-text number in the v2 manuscript is generated directly from scored runs by `drybench/analyze.py`.

## Repository Layout

| Path | Description |
| --- | --- |
| `drybench/samplers.py` | Batched, vectorized logit processors for the suffix-continuation family (`SuffixMatch`: hard / constant / linear / exponential shapes, configurable breaker sets, prompt+generation or generation-only scope), token-level penalties, truncation samplers, yoked placebo, and a line-for-line port of the `text-generation-webui` DRY processor used as a test oracle. |
| `drybench/engine.py` | Model loading and batched sampling loop (contrastive decoding, per-step TV/NLL telemetry, deterministic per-prompt random streams). |
| `drybench/tasks.py` | Loop suite (`paper_prompts.json`, 240 prompts with dev/test split), planted-loop prompts, 2,048-token long-form writing tasks, GSM8K, MMLU (chat CoT, chat 5-shot, completion 5-shot), necessary-repetition suite (240 items across 8 families), and all programmatic scorers. |
| `drybench/plans.py` | Complete experiment grid (methods, strength sweeps, tasks, decoding regimes, and seeds). |
| `drybench/run.py` | Resumable GPU generation worker. |
| `drybench/metrics.py`, `drybench/score.py` | Suffix-extension rate (SER@k), degenerate loop detection, and task scoring from stored token IDs. |
| `drybench/analyze.py` | Regenerates all LaTeX tables (`tables/*.tex`), figures (`figs/*.pdf`), and in-text number macros (`numbers.tex`) from scored runs. |
| `drybench/test_equivalence.py` | Equivalence tests against `text-generation-webui` DRY, Hugging Face `NoRepeatNGramLogitsProcessor`, and stock Transformers logit processors. |
| `drybench/test_engine.py` | Numerical verification of the fast decode path against stock Transformers logits. |
| `drybench/trace_report.py`, `judge.py`, `mauve_eval.py` | Per-step breaker false-positive analysis, blind LLM-judge evaluation, and MAUVE evaluation. |
| `bench/` | `llama.cpp` C++ sampler latency benchmark up to 128K context. |
| `plans/` | Serialized JSON experiment plans for all sweeps. |
| `side/` | Auxiliary evaluation outputs: blind judge verdicts, MAUVE scores, breaker step traces, and `llama.cpp` latency measurements. |
| `paper_out/` | Generated tables, figures, and number macros used in the manuscript. |

> **Large binary artifacts:** Raw generations (6.4 GB) and the 2.92M-row per-generation score table (`scored/all.parquet`, 88 MB) are excluded from the Git repository due to file size limits. Running `drybench.run` + `drybench.score` with the included `plans/` and seeds (`7, 42, 123`) regenerates them deterministically.

## Quickstart (`uv`)

```bash
# Run smoke tests
uv run pytest

# 1. Run full implementation equivalence tests (CPU or GPU)
uv run python -m drybench.test_equivalence
uv run python -m drybench.test_engine <model_dir> 96 float32

# 2. Generate experiment plans and run a worker (resumable; requires --extra eval)
uv run --extra eval python -m drybench.plans plans
uv run --extra eval python -m drybench.run --model <model_dir> --amateur <small_model_dir> \
    --plan plans/loopA.json --out results/main/q7b

# 3. Score generations and regenerate all paper tables, figures, and macros
uv run python -m drybench.score   --root results/main --out scored/all.csv.gz
uv run python -m drybench.analyze --scored scored/all.csv.gz --out paper_out --side side
```

## Using DRY as a Logit Processor

```python
from drybench import samplers as S

spec = S.dry(mult=0.8, base=1.75, L=2, brk="default", scope="full")  # default DRY
spec = S.dry(mult=0.8, base=1.75, L=4, brk="default", scope="gen")   # gentler, gen-only
spec = S.ngram(4, scope="gen")                                        # no-repeat 4-gram (gen-only)
spec = S.dry(shape="linear", L=3, mult=1.0)                           # linear-growth penalty
```

## Citation

```bibtex
@misc{weidmann2026dry,
  title={Don't Repeat Yourself: Stopping Verbatim Loops at Sampling Time},
  author={Philipp Emanuel Weidmann and Allen G. Roush and Judah Goldfeder and Sanjay Basu and Ravid Shwartz-Ziv},
  year={2026},
  eprint={2608.22761},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2608.22761}
}
```

## License

See [LICENSE](LICENSE).
