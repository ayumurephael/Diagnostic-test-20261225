from pathlib import Path
import pandas as pd,numpy as np,json,re,os
from bs4 import BeautifulSoup
R=Path(__file__).resolve().parent
os.chdir(R)
def txt(file):return Path(file).read_text('utf-8')
def tab(head,rows):
    h='<div class="scroller"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head.split('|'))+'</tr></thead><tbody>'
    for row in rows:
        h+='<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>'
    return h+'</tbody></table></div>'
def num(a,places=3):return f'{a:.{places}f}'
def pc(a):return f'{a*100:.2f}%'
def block(what,en):
    h=txt(what+'/section.html').strip()
    h=h.replace('<h2>',f'<span class="eyeline">{en}</span><h2>',1)
    if what=='sg':
        h=h.replace('<h3>对照一',''+txt('extra_notes.html')+'<h3>对照一',1)
    if what=='cal':
        h=h.replace('<h3>先拆开真实推理路径',''+txt('insight.html')+'<h3>先拆开真实推理路径',1)
    return h.replace('；','。')
base=txt('main.html').replace('__TAIL__',txt('tail.html'))
a=pd.read_csv('population.csv')
stream=pd.read_csv('cal/streams.csv').set_index(['file','d'])
p=pd.read_csv('pairs.csv')
f=pd.read_csv('fixed.csv')
s=pd.read_csv('transfer.csv').set_index(['key','mode'])
joint=json.loads(txt('joint.json'))
b=pd.read_csv('affine_transfer.csv')
assert a.file.equals(b.file) and np.max(abs(b.current-a['self']))<1e-10
assert len(p)==310 and len(f)==108 and len(a)==180 and len(stream)==1080
assert (p.noGW_mae==p.noRel_mae).all() and a.unrounded.sum()==0
assert (a.pre_bg_range>1).sum()==77 and (a.max_bg_range>1).sum()==59 and (a.away>0).sum()==169
assert set(a.file)==set(pd.read_csv('unit/census.csv').file)
D=(1,2,4,8,16,32)
points=[]
for r in a.to_dict('records'):
    m=[]
    for d in D:
        u=stream.loc[(r['file'],d)]
        assert r['self_trigger']==u.active and r['T']==u.n
        q=[r[t+str(d)] for t in ['pre_bg_mu','max_bg_mu','pre_bg_q99','max_bg_q99','pre_pos_mu','max_pos_mu']]
        m.append([round(v,7) for v in (q+[u.event_pre_share,u.event_post_share,int(u.ok),r['m'+str(d)],u.normal_pre_share,u.normal_post_share])])
    points.append(dict(s=r['source'],f=r['file'],m=m,r=r['pos_rate'],T=r['T'],active=r['self_trigger'],baseline=r['max'],self=r['self'],gain=r['self']-r['max'],loss=r['max']-r['self'],gap=r['pre_bg_range'],tail=r['pre_bg_range99']))
def tblpair():
    out=[]
    for k,df in [('全部',p),('全正常',p[p.abnormal==0])]:
        for d,g in df.groupby('d'):
            out.append([k+' · '+str(d)+'×',len(g)]+[num(g[i+'_abs'].mean()) for i in ('AB','BC','CD','AD')]+[num((g.D-g.A).mean())])
    return tab('窗口|文件|A→B 平滑|B→C 重归一|C→D 压缩|A→D 总变化|D−A 有符号均值',out)
def cut():
    return tab('干预|8× 均值差|32× 均值差|原路扰动|32× 路扰动',[
        [name]+[num(p[p.d==d][k+'_absmean'].mean()) for d in [8,32]]+[num(p[p.d==32][k+t].mean()) for t in ('_native_impact','_coarse_impact')]
        for k,name in [('z','原模型'),('noATF','绕过 ATF'),('noStat','统计槽清零'),('noTime','ATF 后时间流清零'),('noRel','ATF 后关系流清零'),('noGW','所有 GW 模块输出清零')]])
v=f[f.rate>=0];groups=[('白噪声',f[f.src=='white']),('AR(1)',f[f.src=='smooth']),('真实',v)]
def bars():
    top=max(g.base_gap.mean() for n,g in groups)
    return ''.join(f'<div class="metric {c}"><span>{name} · {q}</span><div><i style="width:{100*g[k].mean()/top:.2f}%"></i></div><b>{g[k].mean():.3f}</b></div>' for name,g in groups for k,q,c in [('base_gap','原模型',''),('all_gap','去统计','hot')])
def fx():
    tags=[('base','原模型'),('amplitude','标准差、IQR'),('extrema','最小、最大'),('change','一阶、二阶差分'),('level','均值、中位数'),('native','仅内部 1× 的八项'),('middle','仅内部 8× 的八项'),('coarse','仅内部 32× 的八项'),('all','全部统计')]
    return tab('置零范围|白噪声均值差|AR 均值差|真实均值差|真实窗内标准差|真实逐点扰动',[[name]+[num(g[k+'_gap'].mean()) for n,g in groups]+[num(v[k+tail].mean()) for tail in ['_sd','_drift']] for k,name in tags])
def syn():
    rows=[]
    for d in D:
        t=s.loc['full'+str(d),'plain'];r=s.loc['full'+str(d),'fit']
        rows.append([str(d)+'×',2048//d,num(t.neg_mu),num(t.pos_mu),pc(t.ap),pc(s.loc[('nostat'+str(d),'plain'),'ap']),num(t.nll,4)+' → '+num(r.nll,4),num(t.brier,4)+' → '+num(r.brier,4)])
    return tab('倍率|格数|正常均值|异常均值|原 AP ↑|去统计 AP ↑|NLL ↓　修正前后|Brier ↓　修正前后',rows)
def move():
    return tab('固定评测方式|直接融合 ↑|逐倍率仿射 ↑|联合逻辑回归 ↑',[[name]+[pc(b[k].mean()) if k else '—' for k in keys] for name,keys in [('按块复制',['nativeAvg','affineBefore','joint']),('12d 最大值',['afterMax','affineMax','jointMax']),('12d ＋ 现行校正',['current','affineSelf',None])]])
def jtable():
    return tab('输入|合成 AP ↑ · 直接|合成 AP ↑ · 联合|斜率（按 1× 至 32×）|截距', [['12d 最大值' if r['after'] else '按块复制',pc(r['AP0']),pc(r['AP']),', '.join(map(num,r['coef'])),num(r['bias'])] for r in joint])
tokens=dict(CSS=txt('style.css'),JS=txt('viewer.js').replace('__DATA__',json.dumps(points,ensure_ascii=False,allow_nan=False,separators=(',',':'))),SG=block('sg','01　/　ROUTING'),UNIT=block('unit','04　/　UNIT INVARIANCE'),CAL=block('cal','05　/　SCALE CALIBRATION'),PAIR=tblpair(),CUT=cut(),FIXBARS=bars(),FCONTROLS=tab('类型|组数|Δ₁ · 1×|Δ₁ · 32×|均值差',[[n,len(g),num(g.int1_d1_0.mean()),num(g.int1_d1_1.mean()),num(g.base_gap.mean())] for n,g in groups]),FIXED=fx(),SYN=syn(),MOVE=move(),JOINT=jtable())
for k,val in tokens.items():
    assert '__'+k+'__' in base,k
    base=base.replace('__'+k+'__',val)
base=base.replace('；','。').replace('和原始','和原始').replace('区别于上表外逐点取绝对值','区别于实验 A 主表逐点取绝对值').replace('合成测试还显示检测能力明显下降。','合成测试还显示检测能力明显下降。')
assert not re.search(r'__[A-Z]+__',base)
soup=BeautifulSoup(base,'html.parser')
ids=[e['id'] for e in soup.select('[id]')]
assert len(set(ids))==len(ids)
for e in soup.select('a[href]'):
    h=e['href']
    if h.startswith('#'):assert h[1:] in ids,h
    elif not h.startswith('http'):assert Path(h).exists(),h
out=R/'MR-TRACE架构诊断.html'
out.write_text(base,'utf8')
print(out,out.stat().st_size,'bytes',len(soup.select('table')),'tables',len(ids),'ids')
