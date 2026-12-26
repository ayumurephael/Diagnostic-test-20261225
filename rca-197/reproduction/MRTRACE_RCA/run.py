#!/usr/bin/env python3
"""MR-TRACE RCA handoff. All defaults operate on local files only."""
import argparse,os,sys,subprocess,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path.insert(0,str(ROOT/'model'))
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(*args):subprocess.run([sys.executable,'-B',*map(str,args)],cwd=ROOT,check=True)
def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','list','doctor','prior','cpu','test','smoke','collect','score','agent','export'])
    parser.add_argument('--out',type=Path,default=ROOT/'local',help='local experiment outputs only')
    parser.add_argument('--device',default='cuda',help='cuda, cuda:0 or cpu')
    parser.add_argument('--jobs',default='anchor,atf',help='stage names or job names, comma-separated. all for every job')
    parser.add_argument('--grid',default=None,choices=['confirm','pilot','locked','wide','deep'])
    parser.add_argument('--data',default=os.getenv('RCA_DATA'),help='authorized benchmark directory')
    parser.add_argument('--portable',action='store_true',help='prepared .npz directory. Report as a separate dataset copy')
    parser.add_argument('--weights',type=Path,default=Path(os.environ.get('MR_TRACE_WEIGHTS', ROOT/'weights/MR-TRACE-19k.pt')))
    parser.add_argument('--cache', type=Path, help='Existing read-only cache directory for score or export')
    parser.add_argument('--record-drift',action='store_true',help='record differences from archive instead of requiring a match, disclose separately')
    parser.add_argument('--audit-ties',action='store_true',help='prior only: diagnose numerical near-ties without changing saved comparisons')
    parser.add_argument('--all-smoke',action='store_true',help='also forward every single job using synthetic measurements')
    parser.add_argument('--dry-run',action='store_true',help='show planned per-job counts, do not collect or score')
    a=parser.parse_args();cmd=a.command
    a.weights=a.weights.expanduser().resolve()
    os.environ['MR_TRACE_WEIGHTS']=str(a.weights)
    if not __debug__:raise RuntimeError('Do not use python -O')
    if cmd=='check':
        entries=(ROOT/'SHA256SUMS').read_text().splitlines()
        for row in entries:
            h,fn=row.split('  ',1)
            if sha(ROOT/fn)!=h:raise ValueError('Integrity error '+fn)
        print('Verified',len(entries),'manifest entries');return
    from app.experiment import run_archive,roster,grid,sha as digest,PUBLIC,TRAINING
    from app.plan import select,STAGES
    jobs=select(a.jobs);out=a.out.expanduser().resolve()
    for p in ('archive','app','model','results','previous','docs','weights','history','tests'):
        if out.is_relative_to(ROOT/p):raise ValueError('Output must be outside the original materials')
    if cmd=='list':
        print('Stages:',', '.join(STAGES))
        for j in jobs:print(j.stage,j.name,j.goal)
        return
    if cmd=='test':run('tests/offline.py');return
    if cmd=='smoke':
        run('tests/forward.py',a.device)
        if a.all_smoke:run('tests/jobs.py',a.device)
        return
    if cmd in ('prior','cpu'):
        if a.dry_run:print('output',out,'mode',cmd,a.grid or 'locked');return
        if cmd=='prior':
            dest=out/'prior'
            run('previous/replay.py','archive','--out',dest)
            run('previous/verify.py','archive','--out',dest)
            run('previous/tables.py',dest)
            run('previous/audit.py',dest,*(['--audit-ties'] if a.audit_ties else []))
            return
        kind=a.grid or 'locked'
        run_archive(out/'cpu'/kind,kind);return
    from app.collect import collect,score_cache,export_old,sources,inputs
    if a.cache is not None and cmd not in ('score','export'):
        parser.error('--cache applies only to score or export')
    cache=a.cache.expanduser().resolve() if a.cache else out/'cache';kind=a.grid or 'pilot'
    if cmd=='export':export_old(cache,out/'extra');return
    if a.dry_run:
        n=0
        for j in jobs:
            m=len(grid(kind,j.window in ('base','pastOnly')));n+=m
            print(j.name,j.stage,j.goal,m)
        print(len(jobs),'jobs',75*len(jobs),'event packs',n,'rules',n*75,'event x rule evaluations')
        return
    if cmd in ('doctor','agent','collect'):
        if not a.data:raise ValueError('Set RCA_DATA or --data. See ../README.md. CPU replay is independent of RCA_DATA.')
        path=Path(a.data).expanduser().resolve()
        if cmd=='doctor':
            import numpy,scipy,torch
            print('numpy',numpy.__version__,'scipy',scipy.__version__,'torch',torch.__version__,'CUDA?',torch.cuda.is_available())
            assert digest(a.weights) in (PUBLIC,TRAINING)
            if a.device.startswith('cuda'):
                if not torch.cuda.is_available():raise RuntimeError('CUDA missing')
                import triton
                print('triton',triton.__version__,'accelerator',torch.cuda.get_device_name(a.device))
            rows=roster()
            for i,f in enumerate(sources(path,a.portable)):
                x,t,ref=inputs(f,[e for e in rows if e['i']==i])
                print('validated',i,x.shape,t.shape,ref.shape)
                del x,t,ref
            print('Input sanity checks passed. Verify anchors before comparing.');return
        collect(jobs,cache,a.device,path,a.weights.resolve(),a.portable,a.record_drift)
    if cmd in ('score','agent'):
        score_cache(jobs,cache,out/'scores'/kind,kind)
if __name__=='__main__':cli()
