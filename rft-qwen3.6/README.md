# Rejection-sampling fine-tuning of Qwen3.6-35B-A3B on dbt tasks: evaluation, audit and report

The second phase of the project, after the environment and verifier rebuild. The base model
Qwen3.6-35B-A3B (revision `995ad96`) and two LoRA adapters trained on its own successful runs were evaluated on the 17
held-out test tasks of the dbt-bench split `v3-s2-frozen-2026-11-17` (test-v1 manifest of
[zhuconv/dbt-bench](https://github.com/zhuconv/dbt-bench)), 8 attempts per task and model (408 runs), and every run
was scored twice:

- **native**: the task's own verifier;
- **native + audit**: native **and** the added verifier layer 1.0 of DBT Bench v2
  (release [`assets-v2-20261203`](https://github.com/zhuconv/dbt-bench/releases/tag/assets-v2-20261203)), applied
  after the fact to each run's saved submission.

| Model | Training labels | Native | Native + audit |
|---|---|---|---|
| base | none | 63/136 (46.3%) | 36/136 (26.5%) |
| `lora-native-v1` | runs passing the native verifier (270 samples) | 65/136 (47.8%) | 37/136 (27.2%) |
| `lora-rs-v1` | native, plus the light audit for data-eng-bench (218 samples) | 65/136 (47.8%) | 43/136 (31.6%) |

95% intervals of the adapter − base differences (bootstrap over tasks, then attempts) all include zero; see the
report. Per-task tables: `results/RESULTS.md` (native) and `results/RESULTS-audit.md` (both).

## Layout

```
report/       main.tex, custom.bib   ACL-format report draft (compile in the ACL Overleaf template); main.pdf
              make_figures.py        figures/ (native+audit only) from results/trials.csv
              analyze_trials.py      per-run behaviour statistics -> trial_stats.json
results/      RESULTS.md, RESULTS-audit.md      final tables
              trials.csv                         one row per run: native, audit layer, native+audit, failed components
              native-summary/<model>/<task>.json bench.py summaries (native rewards of each attempt)
              audit-next-v2/<model>/<task>/<attempt>.json   the audit layer's full output per run
              RESULTS-snapshot-1attempt-a100-incomplete.md  an interrupted 1-attempt run on 3x A100 (superseded)
eval/         serve_vllm_h100.sh   vLLM 0.19.0, TP=2 on 2x H100 80GB, base + both adapters on one server
              serve_vllm_pp3.sh    the same on 3x A100 40GB (pipeline parallel)
              eval_h100.sh         driver: 3 models x 17 tasks x 8 attempts, two passes, writes RESULTS.md
              run_eval_snap.sh     one bench.py process per (model, task), P at a time (run_eval.sh: older copy)
              pipeline.sh          the A100 job: finish lora-native-v1 training, replay check, serve, eval
              summarize_*.py, env.sh
audit/        bin/audit_one.sh     score one saved submission with the v2 layer in a private copy of the task image
              bin/apply_capture.py rebuild the agent's final state: its changes vs the v1 start, applied over v2's start
              bin/in_container.sh, run_all.sh, summarize.py, v1_inventory.py
              v1base/<task>.json   sha256 of every project file at the v1 start (what "changed by the agent" is relative to)
              sanity/              oracle (reference solution) and nop (empty submission) through the harness: 17/17 and 0/17
              trials.tsv, images.txt, dl.tsv    run list, v2 images, v2 task archives
sft-native/   dbt-bench-sft.patch  changes to zhuconv/dbt-bench-sft (BASE_COMMIT) for lora-native-v1: 3-GPU pipeline
                                   parallelism, activation offload and segmented gated-delta-rule for 40GB A100s
              fetch_samples_native.py, gdn_segment.py   new files of that change
              train_lora-native-v1.log, pipeline.log    training log (51 steps) and the job log
```

Not included: the raw Harbor trials (108 GB; agent trajectories of test-split tasks, which must never be used for
training), the captured project and database files, model weights, container images and task archives. The adapter
`lora-rs-v1` and its training data are on Hugging Face
([adapter](https://huggingface.co/lanczos/Qwen3.6-35B-A3B-dbt-bench-LoRA),
[data](https://huggingface.co/datasets/lanczos/dbt-bench-train-rollouts-v1)); the training pipeline is
[zhuconv/dbt-bench-sft](https://github.com/zhuconv/dbt-bench-sft).

## Reproduce

Paths in the scripts are those of the TACC Lonestar6 run (`/scratch/09059/xliaoyi/dbt-work`); `eval/env.sh` sets them.

1. **Serve.** Copy the model to node-local disk (`/tmp/dbt-models/Qwen3.6-35B-A3B`), then
   `LORA2=<lora-native-v1 vLLM dir> MAX_NUM_SEQS=16 eval/serve_vllm_h100.sh`. The server exposes
   `qwen3.6-35b-a3b-base`, `qwen3.6-35b-a3b` (lora-rs-v1) and `qwen3.6-35b-a3b-native` (lora-native-v1). Check both
   adapters with dbt-bench-sft's `eval/check_vllm_adapter.py`: an adapter whose tensor names do not match vLLM's
   model class loads silently and changes nothing.
2. **Evaluate.** `bash eval/eval_h100.sh` (about 5.5 h on 2x H100). Each run uses `bench.py eval` of dbt-bench with
   the test-v1 manifest; re-running resumes.
3. **Audit.** Download the 17 v2 task archives (`audit/dl.tsv`), pull the v2 x86 images (`audit/images.txt`) as SIFs
   and unpack each into a sandbox under `/tmp/audit-sbx/<env_id>`, record the v1 start inventories
   (`v1_inventory.py`), then `bin/run_all.sh` (16 at a time, about 20 min). Each run gets a fresh writable copy of
   its image (`--fakeroot --writable`, host `/tmp` not mounted: the verifier's work directory is `/tmp`).
   `bin/summarize.py` prints the native vs native+audit table.

## Caveats

- The runs used the v1 task versions; the audit is v2's. For 9 tasks (marked † in `RESULTS-audit.md`) v2's
  instruction states rules the v1 instruction did not (types, 0 vs NULL, rounding).
- 16 runs have no usable capture (the agent made its project a symlink); one was a native success and counts as an
  audit failure, as does one run whose audit ended in a verifier error.
- An earlier evaluation of `lora-rs-v1` on 5 of these tasks (15/40 → 26/40) does not replicate here (20/40 → 23/40).
