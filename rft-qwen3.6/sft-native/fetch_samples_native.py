#!/usr/bin/env python3
"""HF dataset -> samples.jsonl for convert.py --label-rule native: every sample of a run whose
task verifier passed (native_pass), audit ignored. 234 runs -> 270 samples. Rows keep the dataset
file order (sorted by trial_name, segment); train.py shuffles them with its fixed seed."""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_samples import FIELDS

ap = argparse.ArgumentParser()
ap.add_argument("--jsonl", required=True, help="local data/samples.jsonl of the dataset")
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args()
rows, runs = [], set()
for line in open(a.jsonl):
    s = json.loads(line)
    if not s.get("native_pass"):
        continue
    assert s["native"] == 1
    out = dict(s, label_field="native", label=1)
    rows.append({k: out.get(k) for k in FIELDS}); runs.add(s["trial_name"])
rows.sort(key=lambda r: (r["trial_name"], r["segment"]))
with open(a.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"runs": len(runs), "samples": len(rows),
                  "by_bench": dict(collections.Counter(r["bench"] for r in rows))}))
