#!/bin/bash
# audit_one.sh TASK MODE OUTDIR [SUBDIR NATIVE]: score one submission with the v2 (layer 1.0) added verifier,
# in a private writable copy of the task image's sandbox (/tmp/audit-sbx/<env_id>, built from sif/<env_id>.sif).
source /scratch/09059/xliaoyi/dbt-work/work/env.sh >/dev/null 2>&1
set -u
A=/scratch/09059/xliaoyi/dbt-work/work/audit-v2
t=$1; mode=$2; out=$3; sub=${4:-/dev/null}; native=${5:-1}
img=$(python3 -c "import json;print(json.load(open('$A/tree/$t/environment/next-v2-image.json'))['env_id'])")
PYC=$(python3 -c "import json;print(json.load(open('$A/tree/$t/tests/next-v2/task.json'))['python'])")
box=/tmp/audit-run/$(basename $out)-$$; rm -rf $box; mkdir -p /tmp/audit-run $out
cp -a /tmp/audit-sbx/$img $box && mkdir -p $box/tests $box/solution $box/audit $box/logs $box/sub
B="-B $A/tree/$t/tests:/tests:ro -B $A/tree/$t/solution:/solution:ro -B $A:/audit:ro -B $out:/logs"
[ "$mode" = capture ] && B="$B -B $sub:/sub:ro"
timeout 3600 apptainer -q exec --fakeroot --writable --no-home --no-mount tmp,cwd,hostfs,bind-paths --pwd /root --cleanenv --env TASK=$t,DB_TYPE=duckdb,MODE=$mode,NATIVE=$native,PYC=$PYC \
  $B $box bash /audit/bin/in_container.sh > $out/run.log 2>&1
echo "rc $?" >> $out/run.log
chmod -R u+w $box 2>/dev/null; rm -rf $box
