"""Checkpoint safety check before the old (torch 1.9) env ever loads it. A .pth file is a pickle: loading it can run code.
1. Static: list every GLOBAL the pickle would import, by reading opcodes (pickletools), executing nothing.
2. Load with torch.load(weights_only=True) (torch >= 1.13), which refuses anything but tensors and plain containers.
3. Re-save only state_dict (+ CLASSES if plain) as the clean file the inference env loads.
Run with the motformer env (torch 1.13.1):  python -I check_checkpoint.py IN.pth OUT.pth"""
import sys, zipfile, pickletools, io, json, hashlib
import torch
src, dst = sys.argv[1], sys.argv[2]
zf = zipfile.ZipFile(src); pk = [n for n in zf.namelist() if n.endswith('data.pkl')]; assert len(pk) == 1, pk
globals_ = set(); prev = []
for op, arg, _ in pickletools.genops(io.BytesIO(zf.read(pk[0]))):
    if op.name == 'GLOBAL': globals_.add(arg.replace(' ', '.'))
    elif op.name == 'STACK_GLOBAL' and len(prev) >= 2: globals_.add('%s.%s' % (prev[-2], prev[-1]))
    if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE'): prev.append(arg)
print('GLOBALS referenced:', sorted(globals_))
SAFE = {'collections.OrderedDict', 'torch._utils._rebuild_tensor_v2', 'torch._utils._rebuild_parameter', 'torch.FloatStorage',
        'torch.LongStorage', 'torch.HalfStorage', 'torch.IntStorage', 'torch.BoolStorage', 'torch.DoubleStorage', 'torch.ByteStorage'}
other = sorted(g for g in globals_ if g not in SAFE); print('OUTSIDE tensor/container allowlist:', other or 'none')
ck = torch.load(src, map_location='cpu', weights_only=True)     # raises if anything unsafe would be constructed
sd = ck['state_dict'] if 'state_dict' in ck else ck
assert all(torch.is_tensor(v) for v in sd.values()); n = sum(v.numel() for v in sd.values())
meta = ck.get('meta', {}) if isinstance(ck, dict) else {}
classes = meta.get('CLASSES') if isinstance(meta, dict) else None
out = {'state_dict': sd}
if isinstance(classes, (list, tuple)) and all(isinstance(c, str) for c in classes): out['meta'] = {'CLASSES': tuple(classes)}
torch.save(out, dst)
h = hashlib.sha256(open(dst, 'rb').read()).hexdigest()
print('weights_only load OK; tensors %d, parameters %.1fM; CLASSES %s' % (len(sd), n/1e6, classes))
print('clean checkpoint', dst, 'sha256', h)
json.dump(dict(source=src, globals=sorted(globals_), outside_allowlist=other, tensors=len(sd), params=n, classes=classes,
               clean=dst, clean_sha256=h), open(dst + '.check.json', 'w'), indent=1)
