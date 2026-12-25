from qa import *
with tempfile.TemporaryDirectory(prefix='mrrpt_',ignore_cleanup_errors=True) as name:
    d=Path(name)
    (d/'check.html').write_text(src.read_text('utf8'),'utf8')
    html=d/'narrow.html'
    html.write_text('<!doctype html><meta charset=utf-8><style>body{margin:0}iframe{border:0}</style><iframe width="390" height="920" src="check.html#view"></iframe>','utf8')
    shot=d/'view.png'
    subprocess.run([chrome,'--headless=new','--no-first-run','--disable-gpu','--disable-background-networking','--disable-sync','--no-default-browser-check','--hide-scrollbars','--force-device-scale-factor=1',f'--user-data-dir={d/"state"}','--window-size=850,960',f'--screenshot={shot}','--run-all-compositor-stages-before-draw','--virtual-time-budget=3600',html.as_uri()],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=55,creationflags=subprocess.CREATE_NO_WINDOW)
    im=Image.open(shot).crop((0,0,390,920))
    im.save(path/'qa400.png')
    print('narrow, colors',len(im.getcolors(100000)))
    assert len(im.getcolors(100000))>50
