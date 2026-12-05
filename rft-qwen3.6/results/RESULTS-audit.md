# dbt-bench test-v1 runs: native vs native+audit (DBT Bench v2 added verifier layer 1.0)
generated Sat Dec  5 13:18:54 CST 2026. Same 408 trials as RESULTS.md (17 tasks x 8 attempts x 3 models). Cell: native passes / n → native+audit passes.
Audit = the v2 release's added layer (assets-v2-20261203, tests/next-v2), run on each trial's captured submission inside the v2 x86 image (audit-v2/bin). The agent's changes vs the v1 start are applied over the v2 start; checked on all 17 tasks: oracle 1, nop 0.
† = v2's instruction states rules (types, 0 vs NULL, rounding) that the v1 instruction the models saw does not; their audit failures may partly reflect those rules.
LoRA native = lora-native-v1 (trained on native-passing runs); LoRA native+audit = lora-rs-v1 (trained on native+audit-passing runs). (+n?) = native pass not scorable (1 missing capture, 1 verifier error).

| Task | base | LoRA native | LoRA native+audit |
|---|---|---|---|
| ade__ade-bench-ana-eng003 † | 8/8 → 4 | 8/8 → 3 | 8/8 → 5 |
| ade__ade-bench-ana-eng004 † | 6/8 → 6 | 6/8 → 6 | 6/8 → 6 |
| ade__ade-bench-ana-eng005 † | 8/8 → 8 | 7/8 → 7 | 8/8 → 8 |
| ade__ade-bench-ana-eng006 † | 0/8 → 0 | 0/8 → 0 | 0/8 → 0 |
| deb__dbt-coupon-effectiveness † | 1/8 → 0 | 1/8 → 0 (+1?) | 2/8 → 0 |
| deb__dbt-customer-risk-scoring | 1/8 → 0 | 0/8 → 0 | 1/8 → 0 (+1?) |
| deb__dbt-fix-email-attribution | 0/8 → 0 | 2/8 → 1 | 0/8 → 0 |
| deb__dbt-fix-multi-touch-attribution | 1/8 → 0 | 0/8 → 0 | 0/8 → 0 |
| deb__dbt-inventory-analysis | 1/8 → 0 | 0/8 → 0 | 0/8 → 0 |
| deb__dbt-order-reconciliation | 6/8 → 4 | 7/8 → 7 | 8/8 → 8 |
| deb__dbt-sales-funnel-analysis | 4/8 → 0 | 5/8 → 0 | 2/8 → 0 |
| deb__dbt-supplier-payment-optimization † | 2/8 → 1 | 2/8 → 1 | 4/8 → 3 |
| deb__dbt-three-way-matching † | 6/8 → 0 | 7/8 → 0 | 4/8 → 0 |
| spider2__marketo001 † | 5/8 → 5 | 6/8 → 5 | 7/8 → 6 |
| spider2__recharge002 | 0/8 → 0 | 0/8 → 0 | 0/8 → 0 |
| spider2__shopify002 † | 6/8 → 0 | 7/8 → 0 | 8/8 → 0 |
| spider2__tickit001 | 8/8 → 8 | 7/8 → 7 | 7/8 → 7 |
| All 17 tasks | **native 63/136 (46.3%) → native+audit 36/136 (26.5%)** | **native 65/136 (47.8%) → native+audit 37/136 (27.2%)** (+1 unknown) | **native 65/136 (47.8%) → native+audit 43/136 (31.6%)** (+1 unknown) |
| 8 clean tasks (no †) | **native 21/64 (32.8%) → native+audit 12/64 (18.8%)** | **native 21/64 (32.8%) → native+audit 15/64 (23.4%)** | **native 18/64 (28.1%) → native+audit 15/64 (23.4%)** (+1 unknown) |
| 9 † tasks | **native 42/72 (58.3%) → native+audit 24/72 (33.3%)** | **native 44/72 (61.1%) → native+audit 22/72 (30.6%)** (+1 unknown) | **native 47/72 (65.3%) → native+audit 28/72 (38.9%)** |

Added-layer components failed by native passes: {('LoRA native', 'checks'): 16, ('LoRA native', 'deliverables'): 22, ('LoRA native+audit', 'checks'): 13, ('LoRA native+audit', 'deliverables'): 18, ('LoRA native+audit', 'ties'): 3, ('LoRA native+audit', 'workflow'): 1, ('base', 'checks'): 13, ('base', 'deliverables'): 23, ('base', 'rebuild'): 1, ('base', 'ties'): 1, ('base', 'workflow'): 3}
Unscored native passes: [('qwen3.6-35b-a3b-native', 'deb__dbt-coupon-effectiveness', 'attempt-04', 'VerifierError: read phase failed: ConversionException: Conversion Error: invalid timestamp field for'), ('qwen3.6-35b-a3b', 'deb__dbt-customer-risk-scoring', 'attempt-07', 'no capture')]
