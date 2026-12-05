#!/bin/bash
# vLLM 0.19.0 (official image, Apptainer) on 2x H100 80GB, tensor parallel 2 (copy of serve_vllm_pp3.sh).
# Same flags as dbt-bench inference/qwen3.6-35b-a3b.json + dbt-bench-sft eval/serve_vllm.sh, except:
#   --tensor-parallel-size 2 (one A100 40GB cannot hold the 67 GB bf16 model) and
#   MAX_NUM_SEQS concurrent requests (the GB200 eval used 1) so trials can run in parallel.
# Names: qwen3.6-35b-a3b-base (base), qwen3.6-35b-a3b (lora-rs-v1), qwen3.6-35b-a3b-native (LoRA-v2, if given)
unset CC CXX C_INCLUDE_PATH CUDA_HOME LD_LIBRARY_PATH  # host gcc/cuda leaking into the container broke Triton (libisl.so.15)
source /scratch/09059/xliaoyi/dbt-work/work/env.sh
MODEL=/tmp/dbt-models/Qwen3.6-35B-A3B
LORAS="qwen3.6-35b-a3b=$WORK_DIR/lora-v1/vllm"
[ -n "$LORA2" ] && LORAS="$LORAS qwen3.6-35b-a3b-native=$LORA2"
NLORA=$(echo $LORAS | wc -w)
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_CACHE_ROOT=/tmp/vllm-cache APPTAINERENV_TRITON_CACHE_DIR=/tmp/vllm-cache/triton
mkdir -p /tmp/vllm-cache
exec apptainer exec --nv -B /tmp -B /scratch/09059/xliaoyi $WORK_DIR/sif/vllm-0.19.0.sif \
  vllm serve $MODEL --served-model-name qwen3.6-35b-a3b-base \
  --host 127.0.0.1 --port ${PORT:-8000} --dtype bfloat16 --max-model-len 131072 \
  --gpu-memory-utilization 0.90 --max-num-seqs ${MAX_NUM_SEQS:-16} \
  --tensor-parallel-size 2 \
  --language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --enable-prefix-caching --generation-config vllm \
  --enable-lora --max-lora-rank 32 --max-loras $NLORA --lora-modules $LORAS \
  --override-generation-config '{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}' \
  --seed ${SEED:-0} "$@"
