"""Stress controls, sign consistency and matched background calibration. No event labels used for scoring."""
import numpy as np
from scipy.special import logsumexp
import json, zipfile, hashlib
from evaluate import R, INPUT, D, KEYS, load, assess, summarize, dump, save
from pooling.rules import scan, evidence as E
def options(v,off,cal):
    center=cal['pred'].astype(float);hist=cal['bg'].astype(float)
    null=np.median(hist,0)
    new={'truncated':center,'floor':off.get('floor',v['pair']),'centered':center-null,
         'placebo':null,'pval':-np.log(((hist>=center).sum(0)+1)/(1+len(hist)))}
    change=E(v['rarity'])+E(v['stat_step'])
    new['calibrated']=(E(new['centered'])+E(v['scan3'])+change)/4
    new['floorFour']=(E(new['floor'])+E(v['scan3'])+change)/4
    if 'polarity' in v:
        new['signedFour']=(.5*(E(v['pair'])+E(v['polarity']))+E(v['scan3'])+change)/4
    new['fineFour']=(E(v['noATF'])+E(v['pair'])+change)/4
    for k in ('earlier','later'):
        if k+'_block' not in off:continue
        block=off[k+'_block'].astype('d')
        new[k+'_base']=logsumexp(block,axis=2).max(0)-np.log(block.shape[-1])
        new[k+'_scan']=scan(block)
        new[k+'_four']=(E(scan(block))+E(off[k+'_pair'])+E(off[k+'_level'])+E(off[k+'_step']))/4
    return new
def main():
    rec=zipfile.ZipFile(INPUT/'records.zip')
    arch=zipfile.ZipFile(INPUT/'stress.zip')
    allrows=json.loads((R/'events.json').read_bytes())
    roster=json.loads(rec.read('meta.json'))
    can=dict(np.load(R/'candidates.npz'))
    out=[];scores={};wide=[];maxdiff=0
    for row,e in zip(allrows,roster,strict=True):
        i,j=e['i'],e['j'];name=f'{i}_{j}'
        assert row['i']==i and row['j']==j
        v={k:can[f'{name}_{k}'] for k in row['scores']}
        cal=load(arch,f'cal/{name}.npz')
        off=load(arch,f'offsets/{name}.npz')
        original=v['after'] if 'after' in v else None
        if e['stop']-e['start']<=256:
            original=load(rec,f'{i}-{j:03d}-base.npz')['native'][0]
        if original is not None:
            maxdiff=max(maxdiff,float(abs(original-cal['pred']).max()))
            np.testing.assert_allclose(original,cal['pred'],rtol=0,atol=1e-6)
        new=options(v,off,cal)
        y=np.isin(e['candidates'],e['targets'])
        ties=[hashlib.sha256(f"{e['release']}|{e['recording']}|{c}".encode()).hexdigest() for c in e['candidates']]
        for k,x in new.items():
            assert np.isfinite(x).all()
            order,r,met=assess(x,y,ties)
            row['scores'][k]=met;row['ranks'][k]=r;row['top'][k]=int(order[0])
            scores[f'{name}_{k}']=x
            wide.append(dict(source=D[i],index=j,event=e['event'],method=k,winner=e['candidates'][order[0]],first_rank=r,**dict(zip(KEYS,met))))
        row['reference_windows']=len(cal['bg'])
        out.append(row)
    print('matched identical checks',maxdiff)
    agg={}
    for label,panels in [('core',[0,1,2]),('proxy',[3])]:
        t=[r for r in out if r['i'] in panels]
        keys=['native','pair','four_native','noATF','scan3','scan1','truncated','floor','placebo','centered','pval','calibrated','floorFour','fineFour']
        if label=='core':keys+=['signedFour']+[p+'_'+k for p in ('earlier','later') for k in ('base','scan','four')]
        keys=[k for k in keys if all(k in r['scores'] for r in t)]
        agg[label]=summarize(t,panels,keys)
        print(label,len(t))
        for k,p in agg[label].items():print(k,np.round(np.array(p['macro'])*100,2),np.round(np.array(p['group'])[:,0]*100,2))
    for prefix in ('earlier','later'):
        q=[r for r in out if r['i']<3 and prefix+'_four' in r['scores']]
        agg[prefix]=summarize(q,[0,1,2],['native','scan3','four_native',prefix+'_base',prefix+'_scan',prefix+'_four'])
        print(prefix,len(q))
    dump('stress.json',agg);dump('full_events.json',out)
    save('stress.csv',wide);np.savez_compressed(R/'stress_scores.npz',**scores)
if __name__=='__main__':main()
