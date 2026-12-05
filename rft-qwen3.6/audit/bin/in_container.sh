#!/bin/bash
# runs inside the v2 image (fakeroot, private overlay). env: NATIVE (0/1), MODE (capture|oracle|nop)
set -u
PY=$PYC
case $MODE in
  capture) $PY -I /audit/bin/apply_capture.py /sub /audit/v1base/$TASK.json || { echo "APPLY FAILED"; exit 3; } ;;
  oracle) bash /solution/solve.sh > /logs/solve.log 2>&1; echo "solve rc $?" ;;
  nop) ;;
esac
mkdir -p /logs/verifier
$PY -I -S /tests/next-v2/run.py snapshot
echo "$NATIVE" > /logs/verifier/native-reward.txt
$PY -I -S /tests/next-v2/run.py verify --native-rc 0 --budget 1800
cp -r /tmp/next-v2-verifier/logs /logs/v2logs 2>/dev/null
