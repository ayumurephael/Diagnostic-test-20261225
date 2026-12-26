"""No event names, candidate IDs, source IDs or labels are used here.
Shape conventions: W windows, R=3 rounds, C candidates, P patches (W,R,C,P).
"""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata

# Each code and its Chinese caption are also exported to docs/methods.csv.
CAL={
'raw':'不校正','lse4':'上轮基线，减 LogSumExp(4z)/4','mean':'减通道均值','median':'减中位数',
'max':'减第一名','second':'减第二名','top2':'减前两名均值','top3':'减前三名均值','top4':'减前四名均值',
'loo':'减最强其他候选','runner23':'减第二与第三名的均值','trim':'两端各裁去一成名次后减均值',
'q75':'减 75% 分位数','q90':'减 90% 分位数','q95':'减 95% 分位数',
'midrange':'减最大值和最小值的均值','halfmean':'减第一名和全体均值的均值',
'highmean':'减 0.75 倍第一名加 0.25 倍均值','high90':'减 0.9 倍第一名加 0.1 倍均值',
'blend2':'减 0.75 倍第一名加 0.25 倍第二名','blend3':'减 0.5 倍第一名加 0.25 倍第二名与第三名',
'std':'按通道做 Z 标准化','robust':'减中位数再除 1.4826 倍 MAD','iqr':'减中位数再除四分位距',
'range':'减最小值后除极差','rank':'通道中间名次取负','ranklog':'负对数名次分位',
'mean1s':'减均值与一个标准差之和','mean2s':'减均值与两个标准差之和',
'hinge2':'两条直线近似前两名的 LogSumExp','hinge3':'三条直线近似前三名的 LogSumExp',
'lse2only':'只对前两名算 LogSumExp(4z)/4','lse4only':'只对前四名算 LogSumExp(4z)/4',
'lse0.5':'相对分系数 0.5','lse1':'相对分系数 1','lse2':'相对分系数 2','lse8':'相对分系数 8'}
SHORT=['raw','lse4','mean','median','max','second','top2','loo','blend2','hinge2','std','high90']
WEIGHTS={'r1':[1,0,0],'r2':[0,1,0],'r3':[0,0,1],'avg':[1,1,1],'ema60':[.60,.24,.16],
'ema70':[.7,.21,.09],'ema80':[.8,.16,.04],'geo4':[4,2,1],'geo16':[16,4,1],
'front2':[2,1,0],'middle':[1,2,1],'early12':[1,1,0]}
def calibrate(z,name):
    """Return same-shaped patch logits, calibrated only across candidates."""
    if name not in CAL:raise KeyError(name)
    if z.shape[-2]<2:raise ValueError('need >=2 candidates')
    if name=='raw':return z
    if name.startswith('lse') and not name.endswith('only'):
        b=float(name[3:]);return z-logsumexp(z*b,axis=-2,keepdims=True)/b
    if name=='mean':return z-z.mean(-2,keepdims=True)
    if name=='median':return z-np.median(z,-2,keepdims=True)
    if name=='max':return z-z.max(-2,keepdims=True)
    if name in ('rank','ranklog'):
        r=rankdata(-z,method='average',axis=-2)
        return -r if name=='rank' else -np.log((r-.5)/z.shape[-2])
    if name.startswith('q'):return z-np.quantile(z,int(name[1:])/100,axis=-2,keepdims=True)
    if name=='trim':
        k=z.shape[-2]//10
        return z-np.sort(z,axis=-2)[...,k:z.shape[-2]-k,:].mean(-2,keepdims=True)
    if name in ('std','mean1s','mean2s'):
        u=z-z.mean(-2,keepdims=True);s=z.std(-2,keepdims=True)
        return u/np.maximum(s,1e-6) if name=='std' else u-int(name[4])*s
    if name in ('iqr','robust'):
        m=np.median(z,axis=-2,keepdims=True)
        s=1.4826*np.median(abs(z-m),axis=-2,keepdims=True) if name=='robust' else np.diff(np.quantile(z,[.25,.75],axis=-2,keepdims=True),axis=0)[0]
        return (z-m)/np.maximum(s,1e-6)
    if name=='range':return (z-z.min(-2,keepdims=True))/np.maximum(np.ptp(z,axis=-2,keepdims=True),1e-6)
    if name=='midrange':return z-(z.min(-2,keepdims=True)+z.max(-2,keepdims=True))/2
    if name in ('halfmean','highmean','high90'):
        f={'halfmean':.5,'highmean':.75,'high90':.9}[name]
        return z-(f*z.max(-2,keepdims=True)+(1-f)*z.mean(-2,keepdims=True))
    k=min(4,z.shape[-2])
    top=np.sort(np.partition(z,-k,axis=-2)[...,-k:,:],axis=-2)[...,::-1,:]
    a,b=top[...,:1,:],top[...,1:2,:]
    if name=='second':return z-b
    if name=='loo':return z-np.where(z==a,b,a)
    if name=='runner23':return z-top[...,1:3,:].mean(-2,keepdims=True)
    if name.startswith('top'):return z-top[...,:int(name[-1]),:].mean(-2,keepdims=True)
    if name=='blend2':return z-(.75*a+.25*b)
    if name=='blend3':return z-(.5*a+.5*top[...,1:3,:].mean(-2,keepdims=True))
    if name in ('hinge2','hinge3'):
        ref=np.maximum(a,(a+b)/2+np.log(2)/4)
        if name=='hinge3' and k>=3:ref=np.maximum(ref,top[...,:3,:].mean(-2,keepdims=True)+np.log(3)/4)
        return z-ref
    if name.endswith('only'):return z-logsumexp(4*top[...,:int(name[3]),:],axis=-2,keepdims=True)/4
    raise KeyError(name)
def crop(z,offset,region):
    if region=='full':return z
    if z.shape[0]!=1:raise ValueError('Local readout requires a single window')
    b=offset//8
    if not 0<=b<z.shape[-1]:raise ValueError('Anchor outside patch range')
    if region=='post':return z[...,b:]
    if region=='pre':return z[...,:max(1,b)]
    l,r=map(int,region.split('x'))
    return z[...,max(0,b-l):b+r]
def temporal(z,mode):
    if mode=='max':return z.max((0,3))
    if mode=='mean':return z.mean(-1).max(0)
    if mode.startswith('top'):
        k=min(int(mode[3:]),z.shape[-1])
        return np.partition(z,-k,axis=-1)[...,-k:].mean(-1).max(0)
    if mode.startswith('run'):
        k=min(int(mode[3:]),z.shape[-1])
        return np.lib.stride_tricks.sliding_window_view(z,k,axis=-1).mean(-1).max((0,3))
    if mode.startswith('lme'):
        b=float(mode[3:]);return (logsumexp(z*b,axis=-1)-np.log(z.shape[-1])).max(0)/b
    raise KeyError(mode)
def weights(q,name):
    if name in WEIGHTS:w=np.asarray(WEIGHTS[name],float)
    else:
        g=np.diff(np.partition(q,-2,axis=-1)[:,-2:],axis=1).ravel()
        c=g/(g+q.std(1)+1e-12)
        if name=='adaptive':w=(1+c)*[4,2,1]
        elif name=='dynamic':
            a,b=.5+.25*c[:2];w=np.array([a,(1-a)*b,(1-a)*(1-b)])
        else:raise KeyError(name)
    return w/w.sum()
def reduce(u,pool,rule):
    """u is already calibrated. 'pre' fuses calibrated scores at matching positions first."""
    if rule.startswith('pre'):
        w=weights(None,rule[3:])
        return temporal((u*w[None,:,None,None]).sum(1,keepdims=True),pool)[0]
    q=temporal(u,pool)
    return (weights(q,rule)[:,None]*q).sum(0)
def simple(logits,h,method='top2',rule='ema60',region='4x8',pool='max'):
    """Input 3 x C x P, h is the number of raw rows before onset. One logit per valid patch."""
    z=np.asarray(logits,dtype=float)
    if z.ndim!=3 or z.shape[0]!=3 or not np.isfinite(z).all():raise ValueError('3 x C x P finite logits required')
    return reduce(calibrate(crop(z[None],h,region),method),pool,rule)
