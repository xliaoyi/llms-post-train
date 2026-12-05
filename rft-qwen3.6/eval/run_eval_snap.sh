#!/bin/bash
# Run test-v1 (17 tasks) x 8 attempts for each served model; one bench.py process per (model, task),
# P of them at a time against the single vLLM server. Re-running resumes (bench.py keeps finished attempts).
# usage: P=12 bash run_eval.sh model1 [model2 ...]
source /scratch/09059/xliaoyi/dbt-work/work/env.sh
export OPENAI_API_KEY=local-no-auth PYTHONDONTWRITEBYTECODE=1
cd $REPO
TASKS=$(python3 -c "
import json; m=json.load(open('release/manifests/test-v1.json'))
ts=sorted(m['tasks'], key=lambda t:-t['native_budgets_sec']['agent'])
print(' '.join(t['task_key'] for t in ts))")
mkdir -p $WORK_DIR/${EVAL_DIR:-eval} $WORK_DIR/logs/${EVAL_DIR:-eval}
for t in $TASKS; do for m in "$@"; do echo "$m $t"; done; done | \
xargs -P ${P:-12} -L 1 bash -c '
  m=$0; t=$1
  "$py" scripts/bench.py eval --manifest test-v1 --tasks $t --attempts ${ATT:-8} \
    --base-url http://127.0.0.1:8000/v1 --model $m --qwen-bundle "$bundle" \
    --assets "$WORK_DIR/assets" --output "$WORK_DIR/${EVAL_DIR:-eval}/$m/$t" > $WORK_DIR/logs/${EVAL_DIR:-eval}/$m--$t.log 2>&1
  echo "$(date +%T) done $m $t exit $?"'
