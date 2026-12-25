from params import R
from pathlib import Path
assert Path.cwd()==R
from zipfile import ZipFile
from hashlib import sha256
import json
for d in ['cal','offsets']:
    assert len(list(Path(d).glob('*.npz')))==652
assert len(json.load(open('depth_check.json')))==24
with ZipFile('stress.zip','w') as z:
    z.write('depth_check.json')
    for d in ['cal','offsets']:
        for p in sorted(Path(d).glob('*.npz')):
            z.write(p)
print(sha256(Path('stress.zip').read_bytes()).hexdigest())
