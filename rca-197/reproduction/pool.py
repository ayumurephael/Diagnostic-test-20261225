"""Matched temporal pooling contrasts. Full scores have already been collected."""
from analyze import *
records=[];track=[]
for arm in MAIN:
    f=fetch(arm,'deep');keys=f['keys'].tolist()
    for scope in ('4x8','full'):
        for cal in ('lse4','second','raw'):
            for weight in ('ema60','avg'):
                base=keys.index('/'.join([arm,scope,cal,'max',weight]))
                for pool in ('mean','lme1','lme4','top2','top3','run2','run4','max'):
                    row='/'.join([arm,scope,cal,pool,weight])
                    sel=keys.index(row)
                    z=f['scores'][:,sel]
                    d=z-f['scores'][:,base]
                    m=avg(z);g=avg(d);lo,hi=paired(d)
                    records.append(dict(id=row,**dict(zip(MET,m.mean(0))),**{'d_'+k:v for k,v in zip(MET,g.mean(0))},**{'lo_'+k:v for k,v in zip(MET,lo)},**{'hi_'+k:v for k,v in zip(MET,hi)},min9=g.min(),better=int((d[:,0]>0).sum()),worse=int((d[:,0]<0).sum()),**{s+'_'+k:v for s,r in zip(SOURCES,m) for k,v in zip(MET,r)}))
                    for i in np.where(d[:,1]!=0)[0]:
                        e=E[i]
                        track.append(dict(variant=row,source=SOURCES[G[i]],event=e['event'],reference_candidate=e['candidates'][f['top'][i,base,0]],candidate=e['candidates'][f['top'][i,sel,0]],d_hit=d[i,1]))
table('temporal_control',records)
table('pooling_flips',track)
print(len(records),len(track))