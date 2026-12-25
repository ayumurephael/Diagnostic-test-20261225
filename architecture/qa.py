from pathlib import Path
import tempfile,subprocess,shutil,os,re,json,sys
from bs4 import BeautifulSoup
from PIL import Image
path=Path(__file__).resolve().parent
src=path/'MR-TRACE架构诊断.html'
chrome=r'C:\Program Files\Google\Chrome\Application\chrome.exe'
test="""<script>
try{
const byId=x=>document.getElementById(x);
const change=(id,k)=>{const t=byId(id);t.selectedIndex=k;t.dispatchEvent(new Event('change'))};
const yes=(x,k)=>{if(!x) throw Error(k)};
yes(byId('file').options.length===180,'count');
const files=new Set();
for(let i=0;i<180;i++){change('file',i);files.add(byId('labelFile').innerText);yes(byId('caseRows').rows.length===6&&!/NaN|undefined/.test(byId('caseRows').innerText+byId('sharePlot').innerHTML),'file '+i)}
yes(files.size===180,'files');
for(let i=0;i<18;i++){change('source',i);change('by',i%5);change('measure',i%3);byId('next').click();byId('prev').click()}
for(let i=0;i<4;i++){change('sg-case',i);change('sg-d',i);change('sg-h',7);change('sg-l',7);change('sg-k',1);yes(byId('sg-grid').querySelectorAll('canvas').length>=3,'heatmaps '+i);yes(byId('sg-read').innerText.length>10,'labels')}
change('sg-case',0);change('sg-d',0);change('source',0);change('by',0);change('measure',0);change('file',27)
const w=document.documentElement.clientWidth;const s=document.documentElement.scrollWidth;
let q=[...document.querySelectorAll('main>section')].map(e=>[e.id,e.clientWidth,e.scrollWidth]);
const meta=document.createElement('meta');meta.name='verify';meta.content=JSON.stringify({w,s,files:files.size,overflow:q.filter(a=>a[2]>a[1]+3),ns:document.querySelectorAll('section').length});document.head.append(meta)
}catch(e){const t=document.createElement('meta');t.name='verify';t.content='ERROR '+e.stack;document.head.append(t)}
</script>"""
def check(width,height,focus):
    with tempfile.TemporaryDirectory(prefix='mrrpt_',ignore_cleanup_errors=True) as name:
        dr=Path(name)
        html=dr/'check.html'
        html.write_text(src.read_text('utf8').replace('</body>',test+'</body>'),'utf8')
        shot=dr/'qa.png'
        p=subprocess.run([chrome,'--headless=new','--no-first-run','--disable-gpu','--disable-background-networking','--disable-sync','--no-default-browser-check','--no-pdf-header-footer','--hide-scrollbars','--force-device-scale-factor=1',f'--user-data-dir={dr/"state"}',f'--window-size={width},{height}',f'--screenshot={shot}','--dump-dom',html.as_uri()+focus],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=55,creationflags=subprocess.CREATE_NO_WINDOW)
        if p.returncode:print(p.returncode,p.stderr.decode('utf8','ignore')[-320:])
        soup=BeautifulSoup(p.stdout,'html.parser')
        tag=soup.find('meta',attrs={'name':'verify'})
        outcome=tag.get('content') if tag else ''
        print(width,outcome or p.stderr.decode('utf8','ignore')[-300:],flush=True)
        if shot.exists():
            im=Image.open(shot); im.thumbnail((970,1150));im.save(path/('qa'+str(width)+'.png'))
        return outcome
res=[check(1440,1170,'')] if __name__=='__main__' else []
assert all(a.startswith('{') and json.loads(a)['w']==json.loads(a)['s'] for a in res)
