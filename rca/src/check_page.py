from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from bs4 import BeautifulSoup
from layout import REPORT as h
import os,shutil
chrome=os.getenv('CHROME_BIN') or shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chrome')
if not chrome:raise SystemExit("Set CHROME_BIN to the installed Chrome executable.")
with TemporaryDirectory() as d:
    p=Path(d)/'test.html'
    test="""<script>
    const q=id=>document.getElementById('ex_'+id);
    const check=(v,msg)=>{if(!v)throw Error(msg)};
    check(q('case').options.length===75,'roster');
    for(let i=0;i<75;i++){
        q('case').value=i;q('case').onchange();
        for(let j of [0,1,2,3]){
            q('stage').value=j;q('stage').onchange();
            check(q('map').querySelectorAll('tbody tr').length===q('rival').options.length,'shape');
            check(q('table').querySelectorAll('tbody tr').length===8,'ranking');
            check(q('traces').querySelectorAll('svg polyline').length===8,'traces');
            check(!q('traces').innerHTML.includes('NaN'),'finite');
        }
    }
    document.body.setAttribute('data-checked','yes')
    </script>"""
    p.write_text(h.read_text(encoding='utf8').replace('</body>',test+'</body>'),encoding='utf8')
    cp=run([str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-extensions','--disable-sync','--disable-background-networking','--user-data-dir='+str(Path(d)/'chrome'),'--dump-dom',p.as_uri()],timeout=180,capture_output=True)
    assert cp.returncode==0,cp.stderr[-400:]
    assert b'data-checked="yes"' in cp.stdout,cp.stderr[-500:]
    print('Chrome verified changing datasets, 75 events, four stages, 8 rankings, matrix dimensions, SVG traces.')
