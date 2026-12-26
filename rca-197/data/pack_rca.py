"""Build the release from a local/ directory. Does not fetch any data or contact GitHub."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, base64, hashlib, io, json, lzma, re, tarfile, zipfile

HERE = Path(__file__).resolve().parent
LIMIT = 43_500_000
GROUPS = ('cache', 'pilot', 'locked', 'wide', 'deep')
EVENTS = [f'{s}-{i:03d}' for s,n in enumerate([29,35,11]) for i in range(n)]
FOUR = ('pair', 'pair_noATF', 'polarity', 'polarity_noATF')
ARM_FILES = ('events.npz', 'examples.csv', 'grid.csv', 'holdout.csv', 'intervals.csv')
PAIRED = ('changed_events.csv','matched.csv','missing_controls.csv','omit_one.csv','round_paths.csv','strata.csv')
CACHE_FIELDS = {'sha','block','native','r1','r2','bounds','anchor','drift','signature','recipe'}
SCORE_FIELDS = {'keys','events','scores','top','rank','ties','expected_hit_random_tie'}
H = lambda b: hashlib.sha256(b).hexdigest()

def build_one(job):
    src,group,arm,files = job
    order = sorted((str(f.relative_to(src).as_posix()),f) for f in files)
    n=0
    digest=hashlib.sha256()
    buf=io.BytesIO()
    with lzma.LZMAFile(buf,'wb',preset=2) as stream:
        with tarfile.open(fileobj=stream,mode='w|',format=tarfile.GNU_FORMAT) as tar:
            for rel,f in order:
                if f.is_symlink() or src not in f.resolve().parents:
                    raise ValueError(f'Unsafe source path: {f}')
                data=f.read_bytes()
                if rel.endswith('.npz'):
                    with zipfile.ZipFile(io.BytesIO(data)) as z:
                        expected=CACHE_FIELDS if group=='cache' else SCORE_FIELDS
                        if sorted(z.namelist())!=sorted(x+'.npy' for x in expected):
                            raise ValueError('Unexpected NPZ field in '+rel)
                elif any(x in data for x in (b'/home/', b'/data1/', b'C:\\', b'D:\\', b'ghp_', b'github_pat_')):
                    raise ValueError('Unexpected path or token in '+rel)
                digest.update(f'{rel}\0{len(data)}\0{H(data)}\n'.encode())
                t=tarfile.TarInfo(rel)
                t.size=len(data)
                tar.addfile(t,io.BytesIO(data))
                n+=t.size
    raw=buf.getvalue()
    return arm, raw, dict(files=len(files),bytes=n,tree=digest.hexdigest(),size=len(raw))

def build(src,out):
    packs=out/'packs'
    packs.mkdir(parents=True,exist_ok=True)
    if list(packs.glob('rca-*.zip')) or (out/'manifest.json').exists():
        raise FileExistsError('Choose a clean output directory')
    arms=sorted(x.name for x in (src/'cache').iterdir() if x.is_dir())
    if len(arms)!=197 or not all(re.fullmatch(r'[A-Za-z0-9_.-]+',x) for x in arms):
        raise ValueError('Expected exactly 197 named arms')
    m=dict(version=1,repository='ayumurephael/Diagnostic-test-20261225',tag='rca-197-19k-v1',
           assets={},groups={})
    for group in GROUPS:
        folder=src/('cache' if group=='cache' else 'scores/'+group)
        indexed=m['groups'][group]={}
        runtime=(folder/'runtime.json').read_bytes()
        if set(json.loads(runtime))!={'code','device','files','gpu','numpy','portable','record_drift','torch','weight'}:
            raise ValueError('Unexpected runtime.json fields')
        indexed['runtime']=base64.b64encode(runtime).decode()
        indexed['arms']={}
        jobs=[]
        preferred=[*FOUR,*[x for x in arms if x not in FOUR]]
        for arm in (preferred if group in ('cache','pilot') else FOUR):
            names=[uid+'.npz' for uid in EVENTS] if group=='cache' else ARM_FILES
            jobs.append((src,group,arm,[folder/arm/x for x in names]))
        if group!='cache':
            extra=sorted(f for f in folder.glob('*.csv') if re.fullmatch(r'(combined|drift)-[0-9a-f]{10}\.csv',f.name))
            jobs.append((src,group,'_tables',extra+[folder/'paired'/x for x in PAIRED]))
        if {f for f in folder.rglob('*') if f.is_file()}!={f for job in jobs for f in job[3]}|{folder/'runtime.json'}:
            raise ValueError(f'Unexpected or missing {group} files')
        n=0
        current=None
        def close():
            if current:
                current.close()
                if dest.stat().st_size>=44_000_000:
                    raise ValueError(dest.name)
                m['assets'][dest.name]=dict(bytes=dest.stat().st_size,sha256=H(dest.read_bytes()))
                print(dest.name,dest.stat().st_size,flush=True)
        with ThreadPoolExecutor(max_workers=(1 if group=='deep' else 4)) as pool:
            for arm,raw,rec in pool.map(build_one,jobs):
                if not current or current.fp.tell()+len(raw)>LIMIT:
                    close()
                    n+=1
                    dest=packs/f'rca-{group}-{n:02d}.zip'
                    current=zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_STORED)
                current.writestr(zipfile.ZipInfo(f'{group}/{arm}.tar.xz'),raw)
                rec['asset']=dest.name
                indexed['arms'][arm]=rec
        close()
    (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    print('release bytes',sum(v['bytes'] for v in m['assets'].values()),flush=True)
    
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('local',type=Path)
    ap.add_argument('--out',type=Path,default=HERE)
    a=ap.parse_args()
    build(a.local.resolve(),a.out.resolve())
