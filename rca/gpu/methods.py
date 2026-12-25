"""Fixed, label-free candidate functions. Higher = stronger evidence. No dataset or target fields."""
import numpy as np
from scipy.special import expit,logsumexp
from scipy.stats import rankdata
import warnings
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
warnings.filterwarnings('ignore',message='Mean of empty slice')
def pct(x):
    return (rankdata(x,method='average')-.5)/len(x)
def vote(*values):
    return np.mean([-np.log1p(-pct(v)) for v in values],axis=0)
def pool(z,beta=1):
    n=np.isfinite(z).sum(-1).clip(1)
    return (logsumexp(z*beta,axis=-1)-np.log(n))/beta
def safe(x):
    return np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)
def statistic(x,a,b):
    # The same past-only 512-point history for every candidate and recording.
    pre=np.asarray(x[a-512:a],float);post=np.asarray(x[a:min(a+256,b)],float)
    def mad(z):
        return np.nanmedian(abs(z-np.nanmedian(z,axis=0)),axis=0)*1.4826
    noise=mad(np.diff(pre,axis=0));level=mad(pre)
    unit=np.nanmax(np.abs(np.concatenate([pre,post])),axis=0)
    floor=np.maximum(1,unit)*1e-8
    nden=np.maximum(noise,floor)
    lden=np.maximum(level,floor)
    shifts=[]; rarity=[]; kick=[]
    for k in 2**np.arange(int(np.log2(len(post)))+1):
        # Compare two means, and score against all historical adjacent mean changes.
        shift=abs(np.nanmean(post[:k],axis=0)-np.nanmean(pre[-k:],axis=0))
        v=np.nan_to_num(pre);ok=np.isfinite(pre)
        sum0=lambda a:np.pad(a.cumsum(0),((1,0),(0,0)))
        t=sum0(v);n=sum0(ok)
        hist=(t[k:]-t[:-k])/(n[k:]-n[:-k]).clip(1)
        diff=abs(hist[k:]-hist[:-k])
        good=(n[k:]-n[:-k])==k
        supported=good[k:]&good[:-k]
        count=supported.sum(0)
        prob=(1+((diff>=shift-floor)&supported).sum(0))/(1+count)
        rarity.append(np.where(np.isfinite(shift),-np.log(prob),0))
        shifts.append(safe(np.log1p(shift/lden)))
        kick.append(safe(np.log1p(shift/nden)))
    # Average evidence over dyadic prefixes to balance point transients and persistent states.
    return dict(rarity=np.mean(rarity,axis=0),innovation=np.mean(kick,axis=0),movement=np.mean(shifts,axis=0))
def candidates(blocks,baseline,stats):
    b=blocks['base']['block'].astype(float)
    v={'orig':np.asarray(baseline)}
    # Conditional pooling controls, two independent levels.
    v['peak']=b.max((0,2))
    v['mean']=(np.where(np.isfinite(b),b,0.).sum(2)/np.isfinite(b).sum(2).clip(1)).max(0)
    v['hot']=pool(b,2).max(0)
    v['evidence']=expit(b).mean(2).max(0) if np.isfinite(b).all() else (expit(b).sum(2)/np.isfinite(b).sum(2).clip(1)).max(0)
    win=expit(blocks['base']['logit'].astype(float))
    v['firstwindow']=win[0]
    v['meanwindow']=win.mean(0)
    v['front']=b[0,:,0]
    v['rival']=pool(b-logsumexp(b,axis=1,keepdims=True)).max(0)
    v['sparse']=pool(np.sort(b,axis=2)[:,:,-int(np.ceil(np.sqrt(b.shape[-1]))):]).max(0)
    v['start']=pool(b[0,:,:int(np.ceil(np.sqrt(b.shape[-1])))])
    # Keep official roots as one evidence source. Inputs to vote never use benchmark labels.
    v['bridge']=vote(v['orig'],stats['rarity'])
    v['motion']=vote(v['orig'],stats['movement'],stats['innovation'])
    v['multi']=vote(v['orig'],stats['movement'],stats['innovation'],stats['rarity'])
    v['cohort']=vote(v['orig'],v['start'],stats['rarity'])
    v['statcontrol']=vote(stats['movement'],stats['innovation'],stats['rarity'])
    if 'boundary' in blocks:
        block=blocks['boundary']['block'][0].astype(float)
        v['ctx']=pool(block[:,32:])
        v['contrast']=v['ctx']-pool(block[:,:32])
        v['joined']=vote(v['orig'],v['ctx'])
        v['jointstat']=vote(v['orig'],v['ctx'],stats['rarity'])
    if 'diff' in blocks:
        v['diff']=pool(blocks['diff']['block'][0,:,32:].astype(float))
        v['twin']=vote(v['ctx'],v['diff'])
        v['full']=vote(v['orig'],v['ctx'],v['diff'],stats['rarity'])
    if 'short' in blocks:
        v['sym']=blocks['short']['logit'][0].astype(float)
        v['views']=vote(v['orig'],v['ctx'],v['diff'],v['sym'])
        v['paired']=vote(v['orig'],v['sym'],stats['rarity'])
    assert all(np.isfinite(a).all() for a in v.values())
    return v
