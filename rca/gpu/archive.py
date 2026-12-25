from params import *
import io,zipfile,json,sys,hashlib
from methods import statistic
from shifted_attention.evaluation.inference import normalizer
def get_info(x,t,ref,a,b):
    pre=x[max(0,a-512):a];post=x[a:b];q=min(a,b-a,256)
    center,scale=normalizer(ref if len(ref) else pre)
    def summaries(mat):
        raw=(mat-center)/scale
        c=np.where(np.isfinite(raw),np.clip(raw,-30,30),0).astype('f')
        _,equiv=np.unique(np.vstack((c,np.isfinite(raw))).T,axis=0,return_inverse=True)
        return dict(equiv=equiv.flatten().tolist(),clip=(abs(raw)>30).mean(0).tolist(),constant=(np.ptp(c,axis=0)==0).tolist())
    return dict(event_input=summaries(post),pair_input=summaries(x[a-q:a+q]),prior_len=len(pre),
                normal_n=len(ref),rarity=statistic(x,a,b)['rarity'].tolist() if len(pre)==512 else None)
def main():
    data=list(panels())
    out='records'
    with zipfile.ZipFile(out+'.zip','w',allowZip64=True) as zipf:
        records=[]
        for i,s,x,t,ref,rows in data:
            for j,e in enumerate(rows):
                assert (R/'output'/f'{i}-{j:03d}-base.npz').exists()
                item={k:e[k] for k in ['recording','release','event','start','stop','targets','candidates','scores','metrics']}
                item.update(i=i,j=j,s=s,views=[])
                if i<3:item.update(get_info(x,t,ref,e['start'],e['stop']))
                for path in (R/'output').glob(f'{i}-{j:03d}-*.npz'):
                    name=path.stem.split('-')[-1]
                    item['views'].append(name)
                    zipf.write(path,path.name)
                for p in (R/'mech').glob(f'{i}_{j}_*.npz'):
                    zipf.write(p,'mech/'+p.name)
                assert len(item['views'])==(8 if i<3 else 2)
                if i<3:
                    assert all((R/'mech'/f'{i}_{j}_{kind}.npz').is_file() for kind in ('pair','after'))
                records.append(item)
        zipf.writestr('meta.json',json.dumps(records,allow_nan=False,ensure_ascii=False).encode('utf8'),compress_type=zipfile.ZIP_DEFLATED)
    print(len(records),sum(len(e['views']) for e in records),sha(out+'.zip'))
if __name__=='__main__':main()
