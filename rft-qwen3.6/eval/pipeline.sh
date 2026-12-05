#!/bin/bash
# Unattended rest of the job: finish LoRA-native training (resume on crash) -> rs-v1 step-1
# replay check -> serve base + lora-rs-v1 + lora-native-v1 -> 17 tasks x 8 attempts each -> RESULTS.md
# Log: work/logs/pipeline.log
set -u
W=/scratch/09059/xliaoyi/dbt-work/work
S=/scratch/09059/xliaoyi/dbt-work/dbt-bench-sft
RUN=$S/runs/lora-native-v1
log() { echo "[$(date '+%F %T')] $*"; }
cd $S
source $S/work/train_env.sh; source $S/train/env.sh
TRAIN_ARGS="--out $RUN --model $MODEL_SNAPSHOT --data work/train_native.jsonl \
  --epochs 3 --global-batch 16 --lr 1e-4 --warmup 5 --min-lr-ratio 0.1 --clip 1.0 --wd 0 \
  --rank 32 --alpha 64 --dropout 0 --targets attn,linear_attn,shared_expert \
  --max-len 131072 --ce-chunk 2048 --moe-chunk 8192 --save-every 8 --seed 0 \
  --pp-gpus 3 --pp-split 14,28 --gdn-segment 16384 --offload-act --offload-recompute-min 64000"

# 1. training: wait for the running process; resume from the newest ckpt if it died early
for try in 1 2 3; do
  pid=$(cat $S/work/train.pid 2>/dev/null)
  while [ -n "$pid" ] && kill -0 $pid 2>/dev/null; do sleep 60; done
  final=$(ls -d $RUN/ckpt-final-step* 2>/dev/null | head -1)
  [ -n "$final" ] && break
  last=$(ls -d $RUN/ckpt-[0-9]* 2>/dev/null | sed 's/.*ckpt-//' | sort -n | tail -1)
  log "training not finished (try $try); resuming from ckpt-${last:-none}"
  RES=""; [ -n "$last" ] && RES="--resume $RUN/ckpt-$last"
  nohup $PY train/train.py $TRAIN_ARGS $RES >> $S/work/train_lora-native-v1.log 2>&1 &
  echo $! > $S/work/train.pid
done
final=$(ls -d $RUN/ckpt-final-step* 2>/dev/null | head -1)
[ -z "$final" ] && { log "FATAL: training did not finish"; exit 1; }
log "training done: $final"

# 2. equivalence check: replay lora-rs-v1 step 1 (its 218 samples, its args) on this 3xA100 setup
if [ ! -f $S/work/replay_rs_v1.log ]; then
  timeout 3600 $PY train/train.py --out $S/runs/replay-rs-v1 --model $MODEL_SNAPSHOT --data work/train.jsonl \
    --epochs 3 --global-batch 16 --lr 1e-4 --warmup 5 --min-lr-ratio 0.1 --clip 1.0 --wd 0 \
    --rank 32 --alpha 64 --dropout 0 --targets attn,linear_attn,shared_expert --max-len 131072 \
    --ce-chunk 2048 --moe-chunk 16384 --save-every 0 --seed 0 --max-steps 1 \
    --pp-gpus 3 --pp-split 14,28 --gdn-segment 16384 --offload-act --offload-recompute-min 64000 \
    > $S/work/replay_rs_v1.log 2>&1
  log "replay step1: $(grep '"step": 1,' $S/work/replay_rs_v1.log | cut -c1-140)"
  log "rs-v1 logged: $(head -1 $S/train/lora-rs-v1/metrics.jsonl | cut -c1-140)"
fi

# 3. vLLM adapter + server
V2=$S/runs/lora-native-v1-vllm
[ -d $V2 ] || $PY adapter/rename_adapter_for_vllm.py $final $V2
cd $W
pkill -u $USER -f "vllm serve /tmp/dbt-models" ; sleep 10
LORA2=$V2 MAX_NUM_SEQS=16 nohup ./serve_vllm_pp3.sh > logs/vllm_eval.log 2>&1 &
echo $! > vllm.pid
for i in $(seq 1 120); do grep -q 'Application startup complete' logs/vllm_eval.log && break; sleep 15; done
grep -q 'Application startup complete' logs/vllm_eval.log || { log "FATAL: vLLM did not start"; exit 1; }
source $W/env.sh
for n in qwen3.6-35b-a3b qwen3.6-35b-a3b-native; do
  log "adapter check $n: $(apptainer exec $W/sif/vllm-0.19.0.sif python3 $S/eval/check_vllm_adapter.py --port 8000 --lora $n 2>&1 | tail -n 2 | tr '\n' ' ')"
done

# 4. eval: 3 models x 17 tasks x 8 attempts; second pass picks up anything unfinished
( while true; do
    { echo "partial, $(date)"; python3 $W/summarize_eval.py qwen3.6-35b-a3b-base qwen3.6-35b-a3b qwen3.6-35b-a3b-native; } > $W/RESULTS-partial.md 2>&1
    sleep 1200; done ) &
PARTIAL=$!
for pass in 1 2; do
  log "eval pass $pass"
  P=14 bash $W/run_eval.sh qwen3.6-35b-a3b-base qwen3.6-35b-a3b qwen3.6-35b-a3b-native >> logs/eval_driver.log 2>&1
done

# 5. results
{
  echo "# dbt-bench test-v1: 17 tasks x 8 attempts, native verifier"
  echo "generated $(date); vLLM 0.19.0 PP=3 on 3x A100 40GB, max_num_seqs 16, 14 concurrent trials"
  echo "columns: base = Qwen3.6-35B-A3B; qwen3.6-35b-a3b = lora-rs-v1 (native+audit data, HF adapter); -native = new LoRA (native-only data)"
  echo
  $W/runtime/venv/bin/python $W/summarize_eval.py qwen3.6-35b-a3b-base qwen3.6-35b-a3b qwen3.6-35b-a3b-native
} > $W/RESULTS.md
kill $PARTIAL 2>/dev/null; cp $W/RESULTS.md $W/RESULTS-partial.md
log "DONE -> $W/RESULTS.md"
