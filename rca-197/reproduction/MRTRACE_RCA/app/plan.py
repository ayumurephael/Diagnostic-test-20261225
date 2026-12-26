"""Fixed pre-forward ablations. A job chooses exactly one window rule, sign and network intervention."""
from dataclasses import dataclass,asdict
@dataclass(frozen=True)
class Job:
    stage:str
    name:str
    goal:str
    transform:str='pos'
    change:str='full'
    window:str='pair'
    ref:str='default'
    shift:int=0
    scale:float=1.
    clip:float=30.
    check:str=''
    def export(self):return asdict(self)
def build():
    a=[]
    def add(stage,name,goal,**kw):a.append(Job(stage,name,goal,**kw))
    # First recapture controls. Match both the archived readout and intermediate stages.
    for v,g,t,w in [('pair','对称窗','pos','pair'),('polarity','反号对称窗','neg','pair'),('base','完整事件','pos','base')]:
        add('anchor',v,'检查同一权重能否复现'+g,transform=t,window=w,check=v+':native')
        add('atf',v+'_noATF',g+'完全绕过 ATF，补采逐轮与逐块分数',transform=t,window=w,change='noATF',check=v+':noATF' if t=='pos' else '')
    add('atf','base_neg','完整事件只反号，分离窗口与反号',transform='neg',window='base')
    add('atf','base_neg_noATF','完整事件反号并绕过 ATF',transform='neg',window='base',change='noATF')
    changes={
    'fineQ':'只有候选侧使用细尺度','fineKV':'只有系统证据使用细尺度',
    'noRelation':'屏蔽关系流并重算证据','noTemporal':'屏蔽时间流并重算证据',
    'q25':'候选仅保留 25% 跨尺度增量','q50':'候选保留一半跨尺度增量','q75':'候选保留 75% 跨尺度增量',
    'kv50':'证据保留一半跨尺度增量','both50':'候选与证据均保留一半跨尺度增量',
    'rel25':'保留四分之一关系流','rel50':'保留一半关系流','rel75':'保留四分之三关系流',
    'fineTime':'时间流回到细尺度，关系流不变','fineRel':'关系流回到细尺度，时间流不变'}
    acer={'noGRU':'跳过 GRU 注入','noCarry':'每轮清空记忆','noFF':'跳过接收侧前馈层','noMessage':'清空系统上下文',
          'uniform':'均匀读取有效证据','fixedRead':'复用第一次读取','noLag':'清零时滞偏置','noCompetition':'取消候选竞争',
          'mass25':'竞争强度调制 25%','mass50':'竞争强度调制 50%','mass100':'完整强度调制',
          'lag50':'时间偏置减半','lag150':'时间偏置放大到 1.5 倍'}
    routing={'route0':'所有层关系注意力输出置零','routeEarly':'前半编码层关闭路由','routeLate':'后半编码层关闭路由',
             'gain005':'正收益再扣 0.05','gain010':'正收益再扣 0.10','gain020':'正收益再扣 0.20',
             'mm1':'仅保留首次分配','mm2':'保留两次分配','noRedund':'将反冗余系数乘零','strongRedund':'反冗余系数乘二'}
    windows={'cap32':'每侧至多 32 点','cap64':'每侧至多 64 点','cap128':'每侧至多 128 点',
        'floor8':'前文至少 8 点','floor16':'前文至少 16 点','floor32':'前文至少 32 点',
        'shortPre':'历史减半','shortPost':'事件侧减半','longPre':'历史加倍但不超过剩余容量',
        'longPost':'事件侧加倍并截断至事件结束','pastOnly':'只看事前的等长历史，测背景偏差',
        'postOnly':'只看等长事件侧','align':'历史长度向上对齐 8 的倍数'}
    for s,t in [('pair','pos'),('polarity','neg')]:
        for stage,options in [('factor',changes),('acer',acer),('route',routing)]:
            for name,goal in options.items():
                cached=name in ('fineQ','fineKV','noRelation','noTemporal','noGRU','noCarry','noFF','noMessage','uniform','fixedRead','noLag','noCompetition')
                add(stage,s+'_'+name,goal,transform=t,change=name,check='pair:'+name if t=='pos' and cached else '')
        for name,goal in windows.items():
            add('context',s+'_'+name,goal,transform=t,window=name)
        for v in (-32,-16,-8,-4,-1,1,4,8,16,32):
            add('shift',s+'_shift'+str(v),'整个事件区间平移 '+str(v)+' 点后重新切窗、求参考、前向',transform=t,shift=v)
        for v in (1,2,3,4,5,6,7):
            add('phase',s+'_phase'+str(v),'向前多读 '+str(v)+' 点，测试 patch 相位',transform=t,window='phase'+str(v))
        for v in (32,64,128,256,512):
            add('reference',s+'_ref'+str(v),'由起点前最近 '+str(v)+' 点估计标准化中心和尺度',transform=t,ref='local'+str(v))
        for v in (3,5,10,20):
            add('reference',s+'_clip'+str(v),'将标准化截断阈值改为 '+str(v),transform=t,clip=v)
        for v in (.5,.75,1.25,1.5):
            add('reference',s+'_scale'+str(v),'固定参考，将标准化值乘 '+str(v)+' 后裁剪',transform=t,scale=v)
        for seed in (17,23,47):
            add('sanity',s+'_perm'+str(seed),'置换候选并逆置换输出，检查顺序依赖',transform=t+'perm'+str(seed))
            add('sanity',s+'_time'+str(seed),'随机打乱时间行，保留时间戳和各通道边际分布',transform=t+'time'+str(seed))
        for v in [4,8,16]:
            for d in [-1,1]:
                add('shift_atf',s+'_noATF_shift'+str(d*v),'绕过 ATF 后平移边界',transform=t,change='noATF',shift=d*v)
    for seed in (17,23,47,71,101):
        add('sanity','randomSigns'+str(seed),'随机选择通道反号，检查全局方向敏感性',transform='rand'+str(seed))
    assert len(a)==len({j.name for j in a})
    return {j.name:j for j in a}
JOBS=build()
STAGES=list(dict.fromkeys(j.stage for j in JOBS.values()))
def select(args):
    names=args.split(',');bad=set(names)-set(JOBS)-set(STAGES)-{'all'}
    if bad:raise KeyError(sorted(bad))
    return [j for j in JOBS.values() if 'all' in names or j.name in names or j.stage in names]
def bounds(a,b,n,j):
    """Explicit half-open row bounds. Requested start must remain valid."""
    a+=j.shift;b+=j.shift
    if not 0<a<b<=n:raise ValueError('Shift outside record')
    h=min(a,b-a,256);l=r=h
    k=j.window
    if k=='base':
        last=max(0,b-a-512)
        starts=list(range(0,last+1,128))
        if starts[-1]!=last:starts.append(last)
        return a,[(a+x,min(b,a+x+512)) for x in starts]
    if k.startswith('cap'):l=r=min(h,int(k[3:]))
    elif k.startswith('floor'):l=min(a,max(h,int(k[5:])))
    elif k.startswith('phase'):l=min(a,h+int(k[5:]));r=min(h,512-l)
    elif k=='shortPre':l=max(1,h//2)
    elif k=='shortPost':r=max(1,h//2)
    elif k=='longPre':l=min(a,h*2,512-r)
    elif k=='longPost':r=min(b-a,h*2,512-l)
    elif k=='pastOnly':r=0
    elif k=='postOnly':l=0
    elif k=='align':l=min(a,8*((l+7)//8))
    elif k!='pair':raise ValueError(k)
    assert 0<=a-l<a+r<=n and l+r<=512
    return a,[(a-l,a+r)]
