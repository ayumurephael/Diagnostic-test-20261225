"""RCA candidate functions. Each call sees a single event, never the ground truth or file identity."""
import numpy as np
from scipy.special import expit
from pooling.rules import evidence as E, scan
def candidates(views,hist):
    b=views['base'];z=b['block'].astype('d')
    assert np.isfinite(z).all()
    # Use sigmoid in fp64 just as the original evaluation adapter.
    v={k:expit(a.astype('d')).max(0) for k,a in b.items() if k not in ('bounds','block','drift','sha','norm')}
    v['peak']=z[:,3].max((0,2))
    for r in range(4):
        v[f'scan{r}']=scan(z[:,r])
    v['roundAvg']=np.mean([E(v[k]) for k in ('r1','r2','native')],0)
    v['roundScan']=np.mean([v[f'scan{r}'] for r in (1,2,3)],0)
    v['first']=b['native'][0].astype('d')
    v['last']=b['native'][-1].astype('d')
    v['rarity']=np.array(hist['center']['level'])
    if 'pair' in views:
        pair=views['pair']
        v['pair']=pair['native'][0].astype('d')
        for k in ('r0','r1','r2','noCarry','noMessage','noGRU','noLag','noCompetition','fixedRead','noATF','noTemporal','noRelation'):
            if k in pair:v['pair_'+k]=pair[k][0].astype('d')
        v['pairScan']=scan(pair['block'][:,3].astype('d'))
        v['paired']=(E(v['native'])+E(v['pair'])+E(v['rarity']))/3
        v['half']=(E(v['native'])+E(v['pair'])+2*E(v['rarity']))/4
        model=(E(v['scan3'])+E(v['pair']))/2
        v['combined']=(model+E(v['rarity']))/2
        v['combined1']=(E(v['scan1'])+E(v['pair_r1'])+2*E(v['rarity']))/4
        v['model2']=model
        for k in ('flux','step','energy','resid'):
            v['stat_'+k]=np.array(hist['center'][k])
            v['combined_'+k]=(2*model+E(v['rarity'])+E(v['stat_'+k]))/4
        # Post-hypothesis factorial. Freeze a single readout over all sources.
        for k in ('r1','r2','native'):
            sc='scan'+str({'r1':1,'r2':2,'native':3}[k])
            pv='pair' if k=='native' else 'pair_'+k
            v['four_'+k]=(E(v[sc])+E(v[pv])+E(v['rarity'])+E(v['stat_step']))/4
            v['rawFour_'+k]=(E(v[k])+E(v[pv])+E(v['rarity'])+E(v['stat_step']))/4
        v['dualStat']=(E(v['rarity'])+E(v['stat_step']))/2
        for alt in ('noRelation','noATF','noGRU','noCarry'):
            if 'pair_'+alt in v:v['four_'+alt]=(E(v['scan3'])+E(v['pair_'+alt])+2*v['dualStat'])/4
        for k in ('early','late'):
            if k in hist:v[k]=(model+E(np.array(hist[k]['level'])))/2
        for k in ('before','after','history','local','residual','polarity'):
            if k in views:v[k]=views[k]['native'][0].astype('d')
        if 'before' in v and 'after' in v:
            v['subtract']=v['after']-v['before']
            v['shift']=v['pair']-v['before']
        if 'polarity' in v:v['signAvg']=(E(v['pair'])+E(v['polarity']))/2
    assert all(np.isfinite(s).all() for s in v.values())
    return v
