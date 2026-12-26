"""Fetch, inspect, verify and unpack the frozen MR-TRACE 19k RCA results."""
from pathlib import Path, PurePosixPath
import argparse, base64, hashlib, io, json, os, shutil, sys, tarfile, tempfile, urllib.request, zipfile

HERE = Path(__file__).resolve().parent
APP = HERE.parent/'reproduction'/'MRTRACE_RCA'
GROUPS = ('cache', 'pilot', 'locked', 'wide', 'deep')
EVENTS = tuple(f'{s}-{i:03d}' for s,n in enumerate((29,35,11)) for i in range(n))
MET = ('MRR','Hit@1','Recall@3')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def check(ok,message):
    if not ok:
        raise ValueError(str(message))

def asset(path, manifest, download):
    meta=manifest['assets'][path.name]
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f'Missing {path}. Supply --download or place this asset in --packs.')
        url=f"https://github.com/{manifest['repository']}/releases/download/{manifest['tag']}/{path.name}"
        print('Downloading',url,file=sys.stderr,flush=True)
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            tmp=Path(d)/path.name
            with urllib.request.urlopen(url,timeout=120) as r,tmp.open('xb') as w:
                shutil.copyfileobj(r,w)
            check(tmp.stat().st_size==meta['bytes'] and sha(tmp.read_bytes())==meta['sha256'],
                  f'Download checksum failure: {path.name}')
            if not path.exists():
                os.replace(tmp,path)
    check(path.stat().st_size==meta['bytes'] and sha(path.read_bytes())==meta['sha256'],
          f'Asset damaged or incorrect: {path}. Move it aside and retry.')

def selected(manifest,args):
    groups=args.group or (['pilot'] if args.command=='query' else list(GROUPS))
    if args.command=='query' and args.vectors and groups[0]!='cache':
        groups=[groups[0],'cache']
    if args.command=='query' and (len(args.arm)!=1 or len(args.group)>1):
        raise ValueError('query needs one --arm and at most one --group')
    wanted=set(args.arm)
    found=set()
    for g in dict.fromkeys(groups):
        section=manifest['groups'][g]
        arms={k:v for k,v in section['arms'].items() if not wanted or k in wanted}
        if args.group and wanted-set(arms):
            raise ValueError(f'{g} does not include {sorted(wanted-set(arms))}')
        if arms:
            found.update(arms)
            yield g,arms,base64.b64decode(section['runtime'],validate=True)
    if wanted-found:
        raise ValueError('Unknown arm(s): '+str(sorted(wanted-found)))

def unpack_stream(path,g,arm,meta):
    with zipfile.ZipFile(path) as z:
        member=f'{g}/{arm}.tar.xz'
        check(z.getinfo(member).file_size==meta['size'],member)
        data=z.read(member)
    digest=hashlib.sha256()
    paths=set()
    n=0
    with tarfile.open(fileobj=io.BytesIO(data),mode='r|xz') as tar:
        for t in tar:
            name=t.name
            rel=PurePosixPath(name)
            prefix=('cache',) if g=='cache' else ('scores',g)
            if arm!='_tables':
                prefix=(*prefix,arm)
            check(t.isfile() and name==rel.as_posix() and not rel.is_absolute() and
                  rel.parts[:len(prefix)]==prefix and '..' not in rel.parts and
                  '\\' not in name and ':' not in name and name not in paths and
                  rel.suffix in ('.csv','.npz') and 0<=t.size<=meta['bytes']-n,
                  'Unexpected member: '+name)
            blob=tar.extractfile(t).read()
            check(len(blob)==t.size,name)
            paths.add(name)
            n+=t.size
            digest.update(f'{name}\0{len(blob)}\0{sha(blob)}\n'.encode())
            yield name,blob
    check(len(paths)==meta['files'] and n==meta['bytes'] and digest.hexdigest()==meta['tree'],
          'Tree checksum mismatch: '+member)

def put(root,name,data,write):
    dest=root/name
    check(root in dest.resolve().parents and not dest.is_symlink(),name)
    if dest.exists() or not write:
        check(dest.is_file() and dest.read_bytes()==data,f'Missing or different file: {dest}')
        return 0
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('xb') as w:
        w.write(data)
    return 1

def query(args,blobs):
    import numpy as np
    arm=args.arm[0]
    g=(args.group or ['pilot'])[0]
    uid=args.event
    i=EVENTS.index(uid)
    result={'group':g,'arm':arm,'event':uid,'source':('MSDS','SWaT','WADI.A2')[int(uid[0])]}
    if 'cache' in blobs:
        with np.load(io.BytesIO(blobs['cache']),allow_pickle=False) as z:
            result.update(recipe=json.loads(str(z['recipe'])),anchor=int(z['anchor']),
                          bounds=z['bounds'].tolist(),block_shape=list(z['block'].shape),
                          score_fields={k:list(z[k].shape) for k in ('native','r1','r2')})
            if args.vectors:
                block=z['block'][:,1:4].astype('float64')
                offset=int(z['anchor']-z['bounds'][0,0])
    if g!='cache':
        with np.load(io.BytesIO(blobs[g]),allow_pickle=False) as z:
            check(z['events'].tolist()==list(EVENTS),'Wrong event ordering')
            keys=z['keys'].tolist()
            if args.readout:
                key=args.readout if args.readout.startswith(arm+'/') else arm+'/'+args.readout
                j=keys.index(key)
            else:
                j=0
            key=keys[j]
            top=z['top'][i,j].tolist()
            vals=z['scores'][i,j].tolist()
            result.update(readout=key,available=len(keys),first_true_rank=int(z['rank'][i,j]),
                          top3_indices=top,tied_at_first=int(z['ties'][i,j]),
                          expected_hit_random_tie_pct=float(z['expected_hit_random_tie'][i,j]),
                          metrics_pct=dict(zip(MET,vals)))
        if (args.app/'archive/results/records.zip').is_file():
            sys.path.insert(0,str(args.app.resolve()))
            from app.experiment import roster,evaluate,vectors
            e=roster()[i]
            result.update(event_name=e['event'],truth=e['targets'],top3=[e['candidates'][k] for k in top])
            if args.vectors:
                v=vectors(block,offset,[tuple(key.split('/')[1:])])
                m,t,rank,ties,expect=evaluate(v,e)
                check(t[0].tolist()==top and m[0].tolist()==vals and rank[0]==result['first_true_rank']
                      and ties[0]==result['tied_at_first'] and expect[0]==result['expected_hit_random_tie_pct'],
                      'Readout differs from archived outputs')
                result['recomputed']=True
                result['channel_scores']=dict(zip(e['candidates'],v[0].tolist()))
        elif args.vectors:
            raise FileNotFoundError('Run python reproduction/MRTRACE_RCA/prepare.py first or supply --app.')
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))

def run(args):
    m=json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
    check(m['version']==1,'Unsupported manifest')
    chosen=list(selected(m,args))
    assets=sorted({a['asset'] for _,arms,_ in chosen for a in arms.values()})
    if args.command=='list':
        for g,arms,_ in chosen:
            print(g,len(arms)-int('_tables' in arms),'arms')
            print('  '+' '.join(k for k in arms if k!='_tables'))
        for name in assets:
            print(name,m['assets'][name]['bytes'])
        print('Total download bytes:',sum(m['assets'][n]['bytes'] for n in assets))
        return
    for name in assets:
        asset(args.packs/name,m,args.download)
    files=size=writes=0
    selected_blobs={}
    write=args.command=='unpack'
    source=args.output if write else getattr(args,'source',None)
    root=source.resolve() if source else None
    def handle(name,blob):
        nonlocal files,size,writes
        if root is not None:
            writes+=put(root,name,blob,write)
        files+=1
        size+=len(blob)
    for g,arms,runtime in chosen:
        base='cache' if g=='cache' else 'scores/'+g
        handle(base+'/runtime.json',runtime)
        for arm,meta in arms.items():
            for name,blob in unpack_stream(args.packs/meta['asset'],g,arm,meta):
                handle(name,blob)
                if args.command=='query' and name.endswith('/'+(args.event+'.npz' if g=='cache' else 'events.npz')):
                    selected_blobs[g]=blob
    if args.command=='query':
        query(args,selected_blobs)
    else:
        print(json.dumps(dict(assets=len(assets),files=files,bytes=size,written=writes,
                              compared_to_local=bool(root and not write),verified=True)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    cmds=p.add_subparsers(dest='command',required=True)
    for name in ('list','verify','unpack','query'):
        s=cmds.add_parser(name)
        s.add_argument('--group',action='append',choices=GROUPS,default=[])
        s.add_argument('--arm',action='append',default=[],required=name=='query')
        if name!='list':
            s.add_argument('--download',action='store_true',help='Fetch missing assets from GitHub Releases')
            s.add_argument('--packs',type=Path,default=HERE/'packs')
        if name=='unpack':
            s.add_argument('--output',type=Path,required=True,help='Destination local/ folder')
        if name=='verify':
            s.add_argument('--source',type=Path,help='Compare every selected byte with a local/ folder')
        if name=='query':
            s.add_argument('--event',required=True,help='e.g. 0-000, 1-023 or 2-004')
            s.add_argument('--readout',help='e.g. 4x8/lse4/max/ema60. Defaults to the first row.')
            s.add_argument('--vectors',action='store_true',help='Recompute all channel scores from cached blocks')
            s.add_argument('--app',type=Path,default=APP)
    args=p.parse_args()
    if args.command=='query':
        if args.event not in EVENTS or '_tables' in args.arm:
            p.error('Invalid event or arm')
        if args.group==['cache'] and (args.vectors or args.readout):
            p.error('Choose an evaluation group for --vectors or --readout')
    try:
        run(args)
    except (OSError,ValueError,KeyError,zipfile.BadZipFile) as e:
        p.exit(1,f'{e}\n')

if __name__=='__main__':
    main()
