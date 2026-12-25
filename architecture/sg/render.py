"""Offline S/G/π explorer and graph-probe report. Python + numpy only."""
import json,base64,numpy as np
from pathlib import Path
def load(x):return json.loads(Path(x+'.json').read_text('utf8'))
p=load('params'); d=load('matrices'); s=load('summary'); extra=load('extra')
a=np.array(p)[0,1,0,0]
for z in d.values():
    n=len(z['corr'])
    chk=(np.log(np.exp(a*np.array(z['patch'])/10000).mean(0))/a-np.array(z['S'][1])/10000)
    assert abs(chk*(1-np.eye(n))).max()<1e-4
    for k in ('S','G','pi','patch'):
        vals=np.array(z[k])
        assert vals.min()>=-10001 and vals.max()<=10001 and vals.shape[1:]==(n,n)
        z[k]=base64.b64encode(vals.astype('<i2').tobytes()).decode()
def dump(z):return json.dumps(z,separators=(',',':'),ensure_ascii=False).replace('</','<\\/')
def ci(x):return f"{x[0]:.4f} [{x[1]:.4f}, {x[2]:.4f}]"
def table(head,rows):
    return '<div style="overflow:auto"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
html="""<section id="sg-probe"><h2>GW-SRSA 读到了什么关系？</h2>
<p><strong>亲和度 S 反映接收方和来源的匹配偏好，G 衡量候选来源在模型表示空间里的重合程度，π 决定实际分给各来源的权重。</strong>在合成数据上，三者的平均矩阵都难以直接指认真实父节点。对 384 个单元联合解码可读出微弱的结构信息，但简单滞后相关仍更强。</p>
<p>这里有一个关键的时间维区别。每个 patch 有独立的查询和键，但代码先把同一窗口内各 patch 的证据汇总，再得到一张 S 和一张 G。每窗有 3 个内部尺度 × 8 层 × 8 头 × 2 个虚拟轨迹槽，共 384 组矩阵。窗口内所有位置共享其通道路由，不妨碍后续读取在不同时间选择不同证据。</p>
<style>
#sg-probe .sg-ctrl{display:flex;flex-wrap:wrap;gap:9px;align-items:center;margin:10px 0}
#sg-probe select{background:#fff;color:#12374a;border:1px solid #a8bdc7;border-radius:6px;padding:5px;font:inherit;max-width:100%}
#sg-probe .sg-ctrl label{font-size:14px;color:#23475c}
#sg-probe .sg-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(235px,100%),1fr));gap:12px}
#sg-probe .sg-grid>div{min-width:0;display:grid;grid-template-columns:1fr;text-align:center;font-size:14px;color:#23475c}
#sg-probe .sg-grid canvas{width:100%;max-width:405px;display:block;margin:auto;cursor:crosshair;aspect-ratio:1}
#sg-probe .sg-read{overflow-wrap:anywhere;color:#153c4a;background:#eef6f6;border-left:3px solid #00847d;padding:10px;font-variant-numeric:tabular-nums}
#sg-probe .sg-note{color:#526b7a;font-size:14px;overflow-wrap:anywhere}
</style>
<h3>实际矩阵与单个通道对</h3>
<div class="sg-ctrl">
<label>案例 <select id="sg-case"><option value="scm">预训练语料 · 已知图</option><option value="controlled">受控 · 复制与传播</option><option value="Exathlon">TSB · Exathlon</option><option value="GECCO">TSB · GECCO</option></select></label>
<label>内部尺度 <select id="sg-d"><option value="-1">全部单元平均</option><option value="0">1×</option><option value="1">8×</option><option value="2">32×</option></select></label>
<label>层 <select id="sg-l"></select></label><label>注意力头 <select id="sg-h"></select></label><label>轨迹槽 <select id="sg-k"></select></label>
</div>
<div id="sg-info" class="sg-note"></div>
<div id="sg-grid" class="sg-grid"></div>
<div class="sg-ctrl"><label>行 i <select id="sg-i"></select></label><label>列 j <select id="sg-j"></select></label><span class="sg-note">点击任意热图查看相同通道对。行接收，列供给。G 的两轴均为来源。</span></div>
<div id="sg-read" class="sg-read" aria-live="polite"></div>
<p class="sg-note">对角线不参与路由，统一留灰。每张图按各自非对角极值着色，浅色低、深色高，跨图比较请看数值。已知图中仅标出非自环直接边，其他案例用绝对相关作参照，常量列的相关置零。矩阵为前向实测，界面四舍五入到小数点后四位。</p>
<details><summary>逐 patch 检查 · 固定 1× 第 1 层第 1 头第 1 槽，切换通道对看聚合前后</summary>
<svg id="sg-spark" viewBox="0 0 820 135" style="width:100%;display:block" role="img" aria-label="逐 patch 余弦与池化后亲和度"></svg><p class="sg-note" id="sg-sdesc"></p></details>
<script>
(()=>{const D=__DATA__,par=__PARAMS__,el=k=>document.getElementById('sg-'+k),fmt=x=>(+x).toFixed(4);
const opt=(k,n,v)=>{el(k).innerHTML=Array.from({length:n},(_,i)=>'<option>'+(i+1)+'</option>').join('');el(k).value=v};
opt('h',8,1);opt('l',8,1);opt('k',2,1);
let Z,n,labels,v;
function init(){
 Z=D[el('case').value]; n=Z.corr.length;
 if(typeof Z.S==='string')for(const k of ['S','G','pi','patch']){
  const b=Uint8Array.from(atob(Z[k]),c=>c.charCodeAt(0)),data=new DataView(b.buffer);
  Z[k]=Float32Array.from({length:b.length/2},(_,i)=>data.getInt16(i*2,true)/10000)
 }
 opt('i',n,1);opt('j',n,2);labels=Z.meta.columns||(Z.lag?Array.from({length:n},(_,i)=>'导出通道 '+(i+1)):['A','B','C','D','A 的副本','−A','A 滞后 128','独立噪声']);
 el('info').textContent=Z.meta.file?Z.meta.file+' · 前 2048 点，'+n+' 通道':Z.lag?'正式 test · 饱和机制 · 祖先 '+Z.meta.ancestor+' · 健康窗 1024 点 · 图边已按导出顺序重排':'独立高斯驱动 · 1024 点 · 1 步传播 · 通道顺序 A、B、C、D、A 副本、−A、长移位、独立噪声';
 draw();
}
function draw(){
 let d=+el('d').value,l=el('l').selectedIndex,h=el('h').selectedIndex,k=el('k').selectedIndex;
 for(const f of ['l','h','k'])el(f).disabled=d<0;
 let ix=d<0?0:1+((d*8+l)*8+h)*2+k,i=el('i').selectedIndex,j=el('j').selectedIndex,idx=i*n+j;
 v=['S','G','pi'].map(f=>Z[f].subarray(ix*n*n,(ix+1)*n*n));
 const edge=Z.lag?Z.lag.flat().map(x=>x?1:0):Z.corr.flat().map(Math.abs);v.push(edge);
 const names=['S · 亲和度','G · 键轨迹冗余','π · 实际路由',Z.lag?'结构图 · 直接边':'|r| · 同时刻相关'];
 let grid=el('grid');grid.replaceChildren();
 v.forEach((a,q)=>{
 let box=document.createElement('div'),c=document.createElement('canvas');c.width=c.height=760;
 const ctx=c.getContext('2d'),pad=60,step=692/n,w=Array.from(a).filter((x,t)=>t%n!==Math.floor(t/n)),lo=Math.min(...w),hi=Math.max(...w);
 const val=t=>hi===lo?0:(t-lo)/(hi-lo),color=q===1?[85,66,141]:q===2?[15,82,144]:q===3?[151,69,35]:[4,103,94];
 ctx.font=(n<12?'34':'23')+'px Arial';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle='#385663';
 for(let r=0;r<n;r++){ctx.fillText(r+1,pad+(r+.5)*step,pad/2);ctx.fillText(r+1,pad/2,pad+(r+.5)*step)}
 a.forEach((x,t)=>{let r=Math.floor(t/n),b=t%n,xx=pad+b*step,yy=pad+r*step,f=val(x);
 ctx.fillStyle=b===r?'#d9e1e5':'rgb('+color.map((u,m)=>Math.round([245,249,250][m]*(1-f)+f*u)).join(',')+')';
 ctx.fillRect(xx,yy,step-2,step-2);
 if(r!==b&&n<12){ctx.fillStyle=f>.57?'white':'#193d4d';ctx.font='23px Arial';ctx.fillText(q===3&&Z.lag?(x?'●':''):x.toFixed(2),xx+step/2,yy+step/2)}
 });
 ctx.strokeStyle='#ff983a';ctx.lineWidth=6;ctx.strokeRect(pad+j*step+2,pad+i*step+2,step-5,step-5);
 c.onclick=evt=>{let rect=c.getBoundingClientRect(),x=Math.floor(((evt.clientX-rect.left)*760/rect.width-pad)/step),y=Math.floor(((evt.clientY-rect.top)*760/rect.height-pad)/step);if(Math.min(x,y)>=0&&Math.max(x,y)<n){el('i').selectedIndex=y;el('j').selectedIndex=x;draw()}};
 box.innerHTML='<b>'+names[q]+'</b>';box.append(c,document.createTextNode(fmt(lo)+' — '+fmt(hi)));grid.append(box)
 });
 const lbl=labels[j]+' → '+labels[i]+'　';
 el('read').textContent=i===j?'自环被屏蔽，通道自身的时间证据另行保留。':lbl+'S '+fmt(v[0][idx])+'　G '+fmt(v[1][idx])+'　π '+fmt(v[2][idx])+'　反向 π '+fmt(v[2][j*n+i])+'　'+(Z.lag?(Z.lag[i][j]?'直接边，滞后 '+Z.lag[i][j]+' 步':'无直接边'):'|r| '+fmt(edge[idx]))+(d<0?'':'　τ '+fmt(par[l][1][h][k])+'　阈值 '+fmt(par[l][0][h][k])+'　γ '+fmt(par[l][2][h][k]));
 const A=Array.from({length:Z.patch.length/(n*n)},(_,p)=>Z.patch[p*n*n+idx]),pool=Z.S[n*n+idx],mean=A.reduce((a,b)=>a+b,0)/A.length;
 const min=Math.min(...A),max=Math.max(...A),Y=y=>100-80*(y-min)/(max-min||1);
 el('spark').innerHTML=i===j?'':'<path fill="none" stroke="#147872" stroke-width="1.8" d="M'+A.map((y,p)=>(66+p*735/(A.length-1))+','+Y(y)).join(' L')+'"/><path stroke="#c15a28" stroke-width="1.6" stroke-dasharray="4,4" d="M66,'+Y(pool)+'H801"/><g fill="#35516a" font-size="14"><text x="4" y="23">'+fmt(max)+'</text><text x="4" y="103">'+fmt(min)+'</text><text x="66" y="124">1</text><text x="801" y="124" text-anchor="end">patch '+A.length+'</text></g>';
 el('sdesc').textContent=i===j?'请改选非对角元素。':'青色为各 patch 的归一化查询与键的内积，均值 '+fmt(mean)+'。橙色虚线为池化后的 S = '+fmt(pool)+'。该槽 τ = '+fmt(par[0][1][0][0])+'，图中逐 patch 数据仅对应此槽。';
}
el('case').onchange=init;for(let k of ['d','h','l','k','i','j'])el(k).onchange=draw;init();
})();
</script>
""".replace('__DATA__',dump(d)).replace('__PARAMS__',dump(p))
