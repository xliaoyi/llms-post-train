import hashlib, json, os, sys
root, suf, excl = sys.argv[1], tuple(sys.argv[2].split(',')), set(sys.argv[3].split(','))
out = {}
for dp, dns, fns in os.walk(root):
    dns[:] = [d for d in dns if d not in excl]
    for fn in fns:
        p = os.path.join(dp, fn)
        if fn.endswith(suf) and os.path.isfile(p):
            out[os.path.relpath(p, root)] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
print(json.dumps(out))
