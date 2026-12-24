#!/usr/bin/env bash
# From Frigg's Lora_Training/outputs. Preserve the original tied embedding choices.
set -euo pipefail
out=q8-controls-v1
mkdir "$out"
quant=orin-q4-v6/build/bin/llama-quantize
sha256sum "$quant" >"$out/sources.sha256"
for size in 0.6B 1.7B 4B; do
  # The short and optimized prompts share the same unmodified weights for each size.
  types=(tied lora)
  if [[ $size == 4B ]]; then types=(base lora branch-lora); fi
  for kind in "${types[@]}"; do
    src="orin-q4-v6/Qwen3-$size-$kind.bf16.gguf"
    if [[ $kind == branch-lora ]]; then src=conditional-F95MKzQx/sizes-v1/4b-e3/bf16.gguf; fi
    f="Qwen3-$size-$kind-Q8_0.gguf"
    sha256sum "$src" >>"$out/sources.sha256"
    "$quant" "$src" "$out/$f" Q8_0 8 >"$out/$f.log" 2>&1
    (cd "$out" && sha256sum "$f" | tee "$f.sha256")
  done
done
