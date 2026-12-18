# Blind LLM-judge study

`pair__<model>__<outputs>__<comparison>.jsonl`: one record per judged pair. The judge saw the prompt
and the two responses in a per-pair random order (`a_shown_first`), without method names, and
returned A / B / tie on four axes. `a` / `b` in the record refer to `method_a` / `method_b`, not
to the shown order. `single__<model>__mtbench.jsonl`: MT-Bench first-turn answers graded 1-10.

The judge is an open-weights reasoning model served locally through an OpenAI-compatible endpoint,
at temperature 0. This is an automatic proxy, not a human study.
