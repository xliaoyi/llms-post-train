"""Native vs native+audit (v2 added layer 1.0) per task and model, from trials.tsv and runs/*/verifier/next-v2.json."""
import json, os, collections
A = '/scratch/09059/xliaoyi/dbt-work/work/audit-v2'
MODELS = ['qwen3.6-35b-a3b-base', 'qwen3.6-35b-a3b-native', 'qwen3.6-35b-a3b']
LABEL = {'qwen3.6-35b-a3b-base': 'base', 'qwen3.6-35b-a3b-native': 'LoRA native', 'qwen3.6-35b-a3b': 'LoRA native+audit'}
STRICTER = {'ade__ade-bench-ana-eng003', 'ade__ade-bench-ana-eng004', 'ade__ade-bench-ana-eng005', 'ade__ade-bench-ana-eng006',
            'deb__dbt-coupon-effectiveness', 'deb__dbt-supplier-payment-optimization', 'deb__dbt-three-way-matching',
            'spider2__marketo001', 'spider2__shopify002'}
rows = [l.rstrip('\n').split('\t') for l in open(f'{A}/trials.tsv')]
cell = collections.defaultdict(lambda: [0, 0, 0, 0])   # native, joint, n, unknown
fails = collections.Counter(); errors = []
for m, t, att, sub, nat in rows:
    nat = 1 if nat not in ('NA',) and float(nat) == 1 else 0
    c = cell[(m, t)]; c[2] += 1; c[0] += nat
    f = f'{A}/runs/{m}/{t}/{att}/verifier/next-v2.json'
    if not nat:
        continue
    if not os.path.exists(f):
        c[3] += 1; errors.append((m, t, att, 'no capture' if sub == '-' else 'no result')); continue
    d = json.load(open(f))
    if d['class'] == 'verifier_error':
        c[3] += 1; errors.append((m, t, att, d.get('error', '')[:100])); continue
    c[1] += d['reward']
    if not d['reward']:
        for k in d.get('failed_components', []):
            fails[(LABEL[m], k)] += 1
tasks = sorted({t for _, t, *_ in rows})
def fmt(c): return f"{c[0]}/{c[2]} → {c[1]}" + (f" (+{c[3]}?)" if c[3] else '')
print('| Task | ' + ' | '.join(LABEL[m] for m in MODELS) + ' |')
print('|---|' + '---|' * len(MODELS))
for t in tasks:
    print(f"| {t}{' †' if t in STRICTER else ''} | " + ' | '.join(fmt(cell[(m, t)]) for m in MODELS) + ' |')
for name, sel in (('All 17 tasks', tasks), ('8 clean tasks (no †)', [t for t in tasks if t not in STRICTER]), ('9 † tasks', [t for t in tasks if t in STRICTER])):
    out = []
    for m in MODELS:
        s = [sum(cell[(m, t)][i] for t in sel) for i in range(4)]
        out.append(f"**native {s[0]}/{s[2]} ({100*s[0]/s[2]:.1f}%) → native+audit {s[1]}/{s[2]} ({100*s[1]/s[2]:.1f}%)**" + (f" (+{s[3]} unknown)" if s[3] else ''))
    print(f'| {name} | ' + ' | '.join(out) + ' |')
print('\nAdded-layer components failed by native passes:', dict(sorted(fails.items())))
if errors: print('Unscored native passes:', errors)
