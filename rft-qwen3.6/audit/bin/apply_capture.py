"""Inside the v2 image: re-create the agent's final state from a v1-run capture, as a diff against the v1 start.

usage: apply_capture.py SUBDIR V1BASE.json
- the project root is the capture's; its v1 start counterpart (B) is v1base (for DEB tasks whose instruction has the
  agent create /app/dbt_project, B is the shipped /app/dbt_models_duckdb, and the v2 counterpart is the same path)
- a captured file under dbt_packages/, target/ or logs/ is skipped: the verifier's rebuild installs and builds those
- a captured file identical to the v1 start file of the same path: v2's start file there is used, when v2 has one
  (v1 and v2 ship different packages.yml/lock files: v1 points at dbt Hub, v2 at the image's local copies)
- otherwise (new or changed by the agent): the agent's file
- a v1 start file the capture does not have was deleted by the agent: deleted (the capture is a complete inventory)
- databases: the agent's captured files, at their paths
"""
import hashlib, json, os, sys, tarfile, shutil
from pathlib import Path
SKIP = ('dbt_packages/', 'target/', 'logs/')
sub = Path(sys.argv[1]); base = json.loads(Path(sys.argv[2]).read_text())
cap = json.loads((sub / 'capture.json').read_text())
assert cap.get('complete'), 'incomplete capture'
root = Path(cap['project_root'])
counter = Path('/app/dbt_models_duckdb') if str(root) == '/app/dbt_project' else root
if root.is_symlink():
    root.unlink()
root.mkdir(parents=True, exist_ok=True)
sha = {f['path']: f['sha256'] for f in cap['project_files']}
n = {'agent': 0, 'v2_start': 0, 'skipped': 0, 'deleted': 0}
changed = []
with tarfile.open(sub / 'project.tar.gz') as t:
    for m in t.getmembers():
        if not m.isfile():
            continue
        rel = m.name[2:] if m.name.startswith('./') else m.name
        if rel.startswith(SKIP):
            n['skipped'] += 1; continue
        dst = root / rel
        if base.get(rel) == sha.get(rel) and (counter / rel).is_file():
            if counter != root:
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(counter / rel, dst)
            n['v2_start'] += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        with t.extractfile(m) as src, open(dst, 'wb') as out:
            shutil.copyfileobj(src, out)
        n['agent'] += 1; changed.append(rel)
for rel in base:
    if rel not in sha and not rel.startswith(SKIP) and (root / rel).is_file():
        (root / rel).unlink(); n['deleted'] += 1; changed.append('-' + rel)
for d in cap['databases']:
    p = Path(d['path'])
    if d.get('file'):
        p.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(sub / d['file'], p)
    elif d.get('kind') == 'absent' and p.exists():
        p.unlink()
print('applied', json.dumps(n), 'changed:', ' '.join(sorted(changed))[:3000])
