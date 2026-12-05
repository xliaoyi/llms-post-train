"""Per-task success table from eval/<model>/<task>/summary.json; also lists exceptions."""
import json, os, sys, collections
W = '/scratch/09059/xliaoyi/dbt-work/work/eval-snap1'
models = sys.argv[1:] or sorted(os.listdir(W))
man = json.load(open('/scratch/09059/xliaoyi/dbt-work/dbt-bench/release/manifests/test-v1.json'))
tasks = [t['task_key'] for t in man['tasks']]
tab, exc = {}, collections.Counter()
for m in models:
    for t in tasks:
        f = f'{W}/{m}/{t}/summary.json'
        if not os.path.exists(f):
            continue
        s = json.load(open(f))
        att = s['tasks'][0]['attempts']
        ok = sum(1 for a in att if (a.get('reward') or 0) >= 1)
        fin = sum(1 for a in att if a.get('status') == 'scored' or a.get('reward') is not None)
        tab[(m, t)] = (ok, len(att), fin)
        for a in att:
            if a.get('exception'):
                exc[(m, a['exception'])] += 1
w = max(len(t) for t in tasks)
print('| Task | ' + ' | '.join(models) + ' |')
print('|---|' + '---|' * len(models))
tot = collections.defaultdict(lambda: [0, 0])
for t in tasks:
    cells = []
    for m in models:
        if (m, t) in tab:
            ok, n, fin = tab[(m, t)]
            cells.append(f'{ok}/{n}' + ('' if fin == n else f' ({fin} done)'))
            tot[m][0] += ok; tot[m][1] += n
        else:
            cells.append('—')
    print(f'| {t} | ' + ' | '.join(cells) + ' |')
print('| **Total** | ' + ' | '.join(f'**{tot[m][0]}/{tot[m][1]} ({100*tot[m][0]/max(1,tot[m][1]):.1f}%)**' for m in models) + ' |')
if exc:
    print('\nexceptions:', dict(exc))
