"""Include the audited data tables and model probes, excluding transport helpers and superseded work."""
from pathlib import Path
import hashlib,zipfile,os,json
R=Path(__file__).resolve().parent
os.chdir(R)
files=[]
for p in sorted(Path('.').rglob('*')):
    if not p.is_file() or 'preliminary-unaligned' in p.parts or p.name=='remote.py':continue
    if p.suffix not in {'.md','.py','.js','.css','.html','.npz','.json','.csv'} and p.name!='sgmodel.tar.gz':continue
    if '__pycache__' in p.parts or any(q.startswith('.') for q in p.parts):continue
    files.append(p)
archive=Path('MR-TRACE诊断实验与复现.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as f:
    for p in files:f.write(p,p.as_posix())
    f.writestr('SHA256SUMS.txt','\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix() for p in files)+'\n')
with zipfile.ZipFile(archive) as f:
    assert f.testzip() is None
    for row in f.read('SHA256SUMS.txt').decode().splitlines():
        sig,filename=row.split('  ',1); assert hashlib.sha256(f.read(filename)).hexdigest()==sig
print(len(files),archive, archive.stat().st_size)
