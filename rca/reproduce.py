"""Offline verification, deterministic replay, and HTML rendering for the frozen 19k release."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results'


def execute(program, *args, replay_dir=None):
    env = os.environ.copy()
    env.pop('MR_RCA_REPLAY_DIR', None)
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    if replay_dir:
        env['MR_RCA_REPLAY_DIR'] = str(replay_dir)
    subprocess.run([sys.executable, '-B', str(ROOT/'src'/program), *args],
                   check=True, cwd=ROOT, env=env)


def compare(x, y):
    if isinstance(x, dict):
        assert x.keys()==y.keys()
        for key in x:
            compare(x[key],y[key])
    elif isinstance(x, list):
        for u,v in zip(x,y,strict=True):
            compare(u,v)
    elif isinstance(x,float):
        if not np.isclose(x,y,rtol=1e-11,atol=1e-12):
            raise AssertionError((x,y))
    elif x!=y:
        raise AssertionError((x,y))


def replay(out):
    execute('evaluate.py','records',replay_dir=out)
    execute('extra.py',replay_dir=out)
    for name in ['summary','stress','events','full_events','atlas','mechanisms','unit-support']:
        a,b=[json.loads((path/(name+'.json')).read_bytes()) for path in (DATA,out)]
        compare(a,b)
    for name in ['metrics.csv','event_scores.csv','stress.csv']:
        with (DATA/name).open(encoding='utf-8-sig',newline='') as a,(out/name).open(encoding='utf-8-sig',newline='') as b:
            for u,v in zip(csv.reader(a),csv.reader(b),strict=True):
                for s,t in zip(u,v,strict=True):
                    if s!=t:
                        compare(float(s),float(t))
    for name in ['candidates.npz','stress_scores.npz']:
        with np.load(DATA/name,allow_pickle=False) as a,np.load(out/name,allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            for key in a.files:
                np.testing.assert_allclose(a[key], b[key], rtol=1e-11, atol=1e-12,err_msg=key)
            print('Replayed',len(a.files),'candidate arrays in',name)
    print("Matched all numerical summaries, per-event scores, diagnostics, and visualization data.")


def main():
    if not __debug__:
        raise RuntimeError("Do not disable assertion checks with python -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['check','replay','render','browser'],nargs='?',default='check')
    args=parser.parse_args()
    if args.mode=='render':
        execute('render.py')
    if args.mode=='browser':
        execute('check_page.py')
    for row in (DATA/'SHA256SUMS').read_text('utf-8').splitlines():
        expected,name=row.split('  ',1)
        if hashlib.sha256((DATA/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Mismatch: '+name)
    execute('validate.py')
    if args.mode=='replay':
        with tempfile.TemporaryDirectory(prefix='rca-19k-') as folder:
            replay(Path(folder))


if __name__=='__main__':
    main()
