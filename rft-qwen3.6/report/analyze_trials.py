"""Per-trial behaviour stats for the report: steps, tool calls, output tokens, wall time, dbt-first habit, timeouts,
plus native / native+audit by source. Reads work/eval and work/audit-v2/runs. Writes report/trial_stats.json."""
import json, glob, os, re, statistics as st, collections, datetime as dt
W = '/scratch/09059/xliaoyi/dbt-work/work'
LAB = {'qwen3.6-35b-a3b-base': 'base', 'qwen3.6-35b-a3b-native': 'lora_native', 'qwen3.6-35b-a3b': 'lora_joint'}
WRITE = {'write_file', 'edit', 'replace', 'edit_file'}
rows = []
for r in glob.glob(f'{W}/eval/*/*/runs/*/jobs/attempt-*/*/result.json'):
    tdir = os.path.dirname(r); p = tdir.split('/'); m, t, att = p[7], p[8], p[-2]
    res = json.load(open(r))
    rw = f'{tdir}/verifier/reward.txt'
    nat = float(open(rw).read()) if os.path.exists(rw) else 0.0
    a = f'{W}/audit-v2/runs/{m}/{t}/{att}/verifier/next-v2.json'
    joint = json.load(open(a))['reward'] if (nat == 1 and os.path.exists(a)) else 0
    steps = calls = 0; dbt_first = None; first_write = None; cmds = []
    try:
        tr = json.load(open(f'{tdir}/agent/trajectory.json'))
        for s in tr['steps']:
            if s.get('source') != 'agent': continue
            steps += 1
            for c in s.get('tool_calls') or []:
                calls += 1
                fn, args = c.get('function_name'), c.get('arguments') or {}
                cmd = args.get('command', '') if isinstance(args, dict) else ''
                if fn in WRITE and first_write is None: first_write = calls
                if fn == 'run_shell_command' and re.search(r'\bdbt\s+(run|build|compile|parse|ls|debug|deps)', cmd) and dbt_first is None:
                    dbt_first = calls
    except Exception:
        pass
    ae = res.get('agent_execution') or {}
    secs = None
    if ae.get('started_at') and ae.get('finished_at'):
        f = lambda x: dt.datetime.fromisoformat(x.replace('Z', '+00:00'))
        secs = (f(ae['finished_at']) - f(ae['started_at'])).total_seconds()
    ar = res.get('agent_result') or {}
    exc = (res.get('exception_info') or {}).get('exception_type')
    rows.append(dict(model=LAB[m], task=t, source=t.split('__')[0], native=nat, joint=joint, steps=steps, calls=calls,
                     out_tok=ar.get('n_output_tokens'), in_tok=ar.get('n_input_tokens'), secs=secs, exc=exc,
                     dbt_before_write=(dbt_first is not None and (first_write is None or dbt_first < first_write))))
json.dump(rows, open('/scratch/09059/xliaoyi/dbt-work/report/trial_stats.json', 'w'))
M = ['base', 'lora_native', 'lora_joint']
med = lambda xs: st.median([x for x in xs if x is not None]) if any(x is not None for x in xs) else None
print('model       n  steps_med calls_med outtok_med  min_med  timeouts dbt_before_write')
for m in M:
    R = [r for r in rows if r['model'] == m]
    print(f"{m:11s} {len(R)} {med([r['steps'] for r in R]):8} {med([r['calls'] for r in R]):8} {med([r['out_tok'] for r in R]):10} {med([r['secs'] for r in R])/60:7.1f} {sum(1 for r in R if r['exc']=='AgentTimeoutError'):8} {sum(r['dbt_before_write'] for r in R)/len(R):.2f}")
print('\nby source: native / joint (n)')
for s in ('ade', 'deb', 'spider2'):
    print(s, '  '.join(f"{m}: {int(sum(r['native'] for r in rows if r['model']==m and r['source']==s))}/{int(sum(r['joint'] for r in rows if r['model']==m and r['source']==s))} ({sum(1 for r in rows if r['model']==m and r['source']==s)})" for m in M))
print('\nsuccess rate by dbt_before_write (native, joint):')
for m in M:
    for v in (True, False):
        R = [r for r in rows if r['model'] == m and r['dbt_before_write'] == v]
        if R: print(f" {m:11s} dbt_first={v!s:5} n={len(R):3} native={sum(r['native'] for r in R)/len(R):.2f} joint={sum(r['joint'] for r in R)/len(R):.2f}")
print('\nsteps median by outcome:')
for m in M:
    print(' ', m, 'pass', med([r['steps'] for r in rows if r['model']==m and r['native']==1]), 'fail', med([r['steps'] for r in rows if r['model']==m and r['native']!=1]))
