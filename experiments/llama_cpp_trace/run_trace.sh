#!/usr/bin/env bash
# usage: run_trace.sh <prompts file in ~/lcmoe-work> <output name>
G=$HOME/models/halogen/huihui-qwen3.8-flash-next-abliterated-v2-unsloth-ud-q4_k_xl-v2-ud-q4_k_xl/unsloth-UD-Q4_K_XL-V2
exec podman run --rm --name lcmoe-trace --device /dev/dri --group-add keep-groups --security-opt seccomp=unconfined \
  -v $G:/model:ro -v $HOME/lcmoe-work:/work -e LCMOE_OUT=/work/$2.bin -e LCMOE_MAX_TOKENS=256 \
  docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv /work/llama.cpp/build/bin/llama-moe-trace \
  -m /model/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf -f /work/$1 -ngl 999 -fa on --load-mode none -c 1024 -b 512
