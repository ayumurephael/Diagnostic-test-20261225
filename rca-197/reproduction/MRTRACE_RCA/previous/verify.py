"""Independently check the leading methods with the production-style numerical readout."""
import argparse,hashlib,io,json,csv,zipfile
from pathlib import Path
import numpy as np
from single_pass import score
from scipy.special import log_softmax
from replay import SOURCE
BEST='polarity/left4right8.rel4-max/'
RULES={'ema':BEST+'rev0.6','dynamic':BEST+'adaptive','round1':BEST+'r1','recall':'polarity/left4right8-max/r1',
       'original':'pair/all.rel4-max/rev0.7','simple':'pair/max/pre-geo0.25','simple2':'pair/max/r2'}
def test(repo,out):
    data=np.load(out/'events.npz');names=data['names'].tolist();m=data['scores'];p=data['pos'];top=data['top']
    check=0;elt=[];matched=[];w32=[]
    with zipfile.ZipFile(repo/'results/records.zip') as arch:
        for ix,e in enumerate(j for j in json.loads(arch.read('meta.json')) if j['i']<3):
            i,j=e['i'],e['j']
            h=min(e['start'],e['stop']-e['start'],256)
            tie=[hashlib.sha256(f"{e['release']}|{e['recording']}|{n}".encode()).hexdigest() for n in e['candidates']]
            for view in ['pair','polarity']:
                with np.load(io.BytesIO(arch.read(f'{i}-{j:03d}-{view}.npz'))) as f:
                    assert f['bounds'].tolist()==[[e['start']-h,e['start']+h]]
                    z=f['block'][0,1:]
                for r,k in RULES.items():
                    if not k.startswith(view+'/'):continue
                    sc,q,w=score(z,h,rule=r)
                    b=names.index(k)
                    order=sorted(range(len(sc)),key=lambda x:(-sc[x],tie[x]))
                    ranks=[rank+1 for rank,c in enumerate(order) if e['candidates'][c] in e['targets']]
                    met=[1/ranks[0],int(1 in ranks),sum(v<=3 for v in ranks)/len(e['targets'])]
                    assert order[:3]==list(top[ix,b]),(ix,r,order[:3],top[ix,b])
                    assert ranks[0]==p[ix,b]
                    np.testing.assert_array_equal(met,m[ix,b]);check+=1
                    if r=='ema':
                        c=h//8
                        sel=z[:,:,max(0,c-4):c+8]
                        ff=log_softmax(4*sel,axis=1).max(-1)/4
                        ff=ff[0]*.6+.4*(.6*ff[1]+.4*ff[2])
                        of=sorted(range(len(ff)),key=lambda x:(-ff[x],tie[x]))
                        w32.append(order[:3]==of[:3])
                        for pos,cand in enumerate(order):
                            elt.append([SOURCE[i],e['event'],e['candidates'][cand],int(e['candidates'][cand] in e['targets']),*q[:,cand],sc[cand],pos+1])
                    if r=='dynamic':matched.append([SOURCE[i],e['event'],*w])
    for path,header,rows in [('candidate_scores.csv',['source','event','candidate','is_target','r1','r2','r3','score','rank'],elt),
                           ('dynamic_weights.csv',['source','event','w1','w2','w3'],matched)]:
        with (out/path).open('w',encoding='utf-8-sig',newline='') as fp:
            t=csv.writer(fp);t.writerow(header);t.writerows(rows)
    print('exact matches',check,'fp32 top-3 identical',sum(w32),'of',len(w32))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repo',type=Path);p.add_argument('--out',type=Path,default=Path('runs'))
    a=p.parse_args();test(a.repo,a.out)
