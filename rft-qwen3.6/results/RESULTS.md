# dbt-bench test-v1: 17 tasks x 8 attempts, native verifier
generated Sat Dec  5 07:09:29 CST 2026; vLLM 0.19.0 TP=2 on 2x H100 80GB, max_num_seqs 16, 16 concurrent trials
columns: base = Qwen3.6-35B-A3B; qwen3.6-35b-a3b = lora-rs-v1 (trained on native+audit-passing runs); -native = lora-native-v1 (trained on native-passing runs)

| Task | qwen3.6-35b-a3b-base | qwen3.6-35b-a3b | qwen3.6-35b-a3b-native |
|---|---|---|---|
| ade__ade-bench-ana-eng003 | 8/8 | 8/8 | 8/8 |
| ade__ade-bench-ana-eng004 | 6/8 | 6/8 | 6/8 |
| ade__ade-bench-ana-eng005 | 8/8 | 8/8 | 7/8 |
| ade__ade-bench-ana-eng006 | 0/8 | 0/8 | 0/8 |
| deb__dbt-coupon-effectiveness | 1/8 | 2/8 | 1/8 |
| deb__dbt-customer-risk-scoring | 1/8 | 1/8 | 0/8 |
| deb__dbt-fix-email-attribution | 0/8 | 0/8 | 2/8 |
| deb__dbt-fix-multi-touch-attribution | 1/8 | 0/8 | 0/8 |
| deb__dbt-inventory-analysis | 1/8 | 0/8 | 0/8 |
| deb__dbt-order-reconciliation | 6/8 | 8/8 | 7/8 |
| deb__dbt-sales-funnel-analysis | 4/8 | 2/8 | 5/8 |
| deb__dbt-supplier-payment-optimization | 2/8 | 4/8 | 2/8 |
| deb__dbt-three-way-matching | 6/8 | 4/8 | 7/8 |
| spider2__marketo001 | 5/8 | 7/8 | 6/8 |
| spider2__recharge002 | 0/8 | 0/8 | 0/8 |
| spider2__shopify002 | 6/8 | 8/8 | 7/8 |
| spider2__tickit001 | 8/8 | 7/8 | 7/8 |
| **Total** | **63/136 (46.3%)** | **65/136 (47.8%)** | **65/136 (47.8%)** |

exceptions: {('qwen3.6-35b-a3b-base', 'AgentTimeoutError'): 3, ('qwen3.6-35b-a3b', 'AgentTimeoutError'): 2, ('qwen3.6-35b-a3b-native', 'AgentTimeoutError'): 4}
