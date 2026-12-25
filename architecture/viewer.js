(()=>{
const rows=__DATA__,D=[1,2,4,8,16,32], el=id=>document.getElementById(id), sel=el('file'),src=el('source');
const nice=(x,n=2)=>Number(x).toFixed(n),pct=x=>nice(100*x)+'%', colors=['#365d8d','#bc5a2b'];
src.append(new Option('全部来源',''));[...new Set(rows.map(x=>x.s))].sort().forEach(x=>src.append(new Option(x,x)));
function plot(x){
 const k=Number(el('measure').value),a=x.m.map(z=>z[k]),b=x.m.map(z=>z[k+1]);
 let lo=Math.floor(2*Math.min(...a,...b))/2,hi=Math.ceil(2*Math.max(...a,...b))/2;if(hi-lo<1){lo-=.5;hi+=.5}
 const Y=z=>30+155*(hi-z)/(hi-lo),X=i=>66+74*i,tx=(i,j,t,c='#486074',align='middle',sz=13)=>'<text x="'+i+'" y="'+j+'" fill="'+c+'" text-anchor="'+align+'" font-size="'+sz+'">'+t+'</text>';
 let h='<svg viewBox="0 0 500 231" role="img" aria-label="六倍率逐路统计的前后对照">';
 for(let j=0;j<=4;j++){let v=lo+(hi-lo)*j/4;h+='<path stroke="#d4dee3" d="M53 '+Y(v)+' H470"/>'+tx(47,Y(v)+4,nice(v),undefined,'end',12)}
 for(let i=0;i<6;i++)h+=tx(X(i),209,D[i]+'×');
 [a,b].forEach((s,j)=>{let c=colors[j];h+='<polyline fill="none" stroke="'+c+'" stroke-width="2" points="'+s.map((y,i)=>X(i)+','+Y(y)).join(' ')+'"/>';s.forEach((y,i)=>h+='<circle cx="'+X(i)+'" cy="'+Y(y)+'" r="'+(j?3.5:5)+'" fill="'+c+'"><title>'+D[i]+'×　'+nice(y,4)+'</title></circle>')});
 el('pairedPlot').innerHTML=h+'</svg>';
 let g='<svg viewBox="0 0 500 231" role="img" aria-label="各路异常点的分数贡献份额">';
 D.forEach((d,i)=>{let v=x.m[i],y=15+i*35;g+=tx(40,y+14,d+'×',undefined,'end');[v[6],v[7]].forEach((t,j)=>{g+='<rect x="50" y="'+(y-5+j*12)+'" width="'+t*365+'" height="9" fill="'+colors[j]+'"/>'+tx(55+t*365,y+3+j*12,nice(100*t,1)+'%',colors[j],'start',11.5)})});el('sharePlot').innerHTML=g+'</svg>';
 const tag=x.active?'强分支':'轻分支';
 el('readouts').innerHTML=['长度 <b>'+x.T.toLocaleString()+'</b>','异常占比 <b>'+pct(x.r)+'</b>','校正路径 <b>'+tag+'</b>','VUS-PR <b>'+pct(x.baseline)+' → '+pct(x.self)+'</b>'].map(t=>'<span>'+t+'</span>').join('');
 el('labelFile').textContent=x.f;
 el('caseRows').innerHTML=x.m.map((r,i)=>'<tr>'+[D[i]+'×',r[8]?'达标':'未达标',...r.slice(0,6).map(z=>nice(z,3)),pct(r[9]),pct(r[10]),pct(r[11])].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
}
function draw(){plot(rows[Number(sel.value)]);el('prev').disabled=sel.selectedIndex<1;el('next').disabled=sel.selectedIndex>=sel.options.length-1}
function list(first=false){
 let ids=rows.map((x,i)=>i).filter(i=>!src.value||rows[i].s===src.value);
 if(el('by').value!=='f')ids.sort((a,b)=>rows[b][el('by').value]-rows[a][el('by').value]);
 sel.replaceChildren();ids.forEach((i,j)=>sel.append(new Option((j+1)+' / '+ids.length+'　'+rows[i].f,i)));
 if(first)sel.value=rows.findIndex(x=>x.s==='GHL');draw()
}
src.onchange=el('by').onchange=()=>list();el('measure').onchange=sel.onchange=draw;
el('prev').onclick=()=>{sel.selectedIndex=Math.max(0,sel.selectedIndex-1);draw()};el('next').onclick=()=>{sel.selectedIndex=Math.min(sel.options.length-1,sel.selectedIndex+1);draw()};list(true);
const nav=[...document.querySelectorAll('nav a')];
function light(){let k=nav.filter(x=>document.getElementById(x.hash.slice(1)).getBoundingClientRect().top<112).pop()||nav[0];nav.forEach(x=>x.classList.toggle('active',x===k))}
window.addEventListener('scroll',light,{passive:true});light();
})();
