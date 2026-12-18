#!/bin/bash
# latency.sh -- end-to-end cost of DRY in llama.cpp (the production C++ implementation).
# Run under gpuq (CUDA_VISIBLE_DEVICES selects the GPU).
cd "${ROOT:-$PWD}"
GPU=${CUDA_VISIBLE_DEVICES:-0}
OUT=results/latency; mkdir -p $OUT/prompts
IMG=ghcr.io/ggml-org/llama.cpp:full-cuda
MODEL=/gguf/Llama-3.2-3B-Instruct-f16.gguf
python bench/make_latency_prompts.py $OUT/prompts
run() {  # run <tag> <ctx> <promptfile> <extra sampler args...>
  tag=$1; ctx=$2; pf=$3; shift 3
  for rep in 1 2 3; do
    log=$OUT/${tag}__ctx${ctx}__$(basename $pf .txt)__r$rep.log
    [ -s $log ] && grep -q "sampling time" $log && continue
    sudo -n docker run --rm --gpus "device=$GPU" -v $PWD/gguf:/gguf:ro \
      -v $PWD/$OUT/prompts:/prompts:ro --entrypoint /app/llama-completion $IMG \
      -m $MODEL -f /prompts/$pf -n 256 -c $ctx -ngl 99 -no-cnv --no-display-prompt \
      --seed $rep --temp 1.0 --perf --ignore-eos "$@" > $log 2>&1
    grep -E "sampling time|eval time" $log | tr -s " " | cut -c1-150
  done
}
for ctx in 4096 32768 65536 131072; do
  for kind in book loop; do
    pf=${kind}_${ctx}.txt
    run none $ctx $pf --samplers "temperature"
    # window = the whole context (this build does not accept -1)
    run rep  $ctx $pf --samplers "penalties;temperature" --repeat-penalty 1.1 --repeat-last-n $ctx
    run dry  $ctx $pf --samplers "dry;temperature" --dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n $ctx
  done
done
# dependence on the allowed length L and on the lookback window, at a 32K context
for L in 1 4 8 16; do
  run dryL$L 32768 book_32768.txt --samplers "dry;temperature" --dry-multiplier 0.8 --dry-allowed-length $L --dry-penalty-last-n 32768
done
for N in 1024 4096 16384; do
  run dryN$N 32768 book_32768.txt --samplers "dry;temperature" --dry-multiplier 0.8 --dry-penalty-last-n $N
done
echo LATENCY_DONE
