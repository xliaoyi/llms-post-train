#!/bin/bash
# Full eval on the 2xH100 node (job 3632833): base, lora-rs-v1 (native+audit labels), lora-native-v1 (native labels)
# x 17 test-v1 tasks x 8 attempts, native verifier. Two passes (2nd resumes anything unfinished). Results -> RESULTS.md
W=/scratch/09059/xliaoyi/dbt-work/work; cd $W
M="qwen3.6-35b-a3b-base qwen3.6-35b-a3b qwen3.6-35b-a3b-native"
( while true; do { echo "partial, $(date)"; python3 $W/summarize_eval.py $M; } > $W/RESULTS-partial.md 2>&1; sleep 900; done ) &
PARTIAL=$!
for pass in 1 2; do echo "[$(date '+%F %T')] eval pass $pass"; EVAL_DIR=eval ATT=8 P=16 bash $W/run_eval_snap.sh $M; done
{ echo "# dbt-bench test-v1: 17 tasks x 8 attempts, native verifier"
  echo "generated $(date); vLLM 0.19.0 TP=2 on 2x H100 80GB, max_num_seqs 16, 16 concurrent trials"
  echo "columns: base = Qwen3.6-35B-A3B; qwen3.6-35b-a3b = lora-rs-v1 (trained on native+audit-passing runs); -native = lora-native-v1 (trained on native-passing runs)"
  echo; python3 $W/summarize_eval.py $M; } > $W/RESULTS.md
kill $PARTIAL; cp RESULTS.md RESULTS-partial.md; echo "[$(date '+%F %T')] DONE"
