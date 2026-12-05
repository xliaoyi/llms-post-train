#!/bin/bash
# score every captured trial in trials.tsv with the v2 added layer (skip finished ones)
cd /scratch/09059/xliaoyi/dbt-work/work/audit-v2
awk -F'\t' '$4!="-"' trials.tsv | xargs -P ${P:-16} -L 1 bash -c '
  out=$PWD/runs/$0/$1/$2; [ -f $out/verifier/next-v2.json ] && exit 0
  n=$4; [ "$n" = NA ] && n=0; n=${n%.*}
  bin/audit_one.sh $1 capture $out $3 $n; echo "$(date +%T) $0 $1 $2 $(grep -o "reward [01] ([a-z_]*)" $out/run.log)"'
echo ALL DONE
