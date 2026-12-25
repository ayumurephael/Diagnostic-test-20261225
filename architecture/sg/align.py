"""Rebuild directed lag graph in the exact channel order exported on disk."""
from pathlib import Path
import scm, numpy as np, json, tarfile
release=Path('/data1/zhangchen/2026-12-04/release-2016k-data-generator')
def aligned(src):
    split=src.stem.split('-')[0]
    if split not in ('train','test'):return np.load(src)
    root=release/split
    orders=np.load(root/'build/order-8.npy',mmap_mode='r')
    pack=dict(np.load(src))
    rows=json.loads(str(pack['meta']))
    for i,row in enumerate(rows):
        rec=Path(row['receipt'])
        receipt=json.loads((root/'receipts'/rec).read_bytes())
        loc,entry=next((l,v) for l,v in enumerate(receipt['rows']) if v['id']==row['id'])
        serial=int(rec.stem.split('-')[-1])+loc
        order=orders[serial]
        with tarfile.open(root/receipt['private']) as tar:
            meta=json.load(tar.extractfile(entry['id']+'.replay.json'))
        assert np.array_equal(np.argsort(meta['physical_to_exported']),order)
        assert sorted([ev['sensor'] for ev in meta['events']])==sorted([meta['physical_to_exported'][ev['target']] for ev in meta['events']])
        w=scm.world(split,8,row['family'],row['ancestor'])
        cnt,parents,lags=w.args[:3]
        edge=np.zeros((8,8),int)
        for ix in range(8):
            edge[ix,parents[ix,:cnt[ix]]]=lags[ix,:cnt[ix]]
        np.fill_diagonal(edge,0)
        pack['edges'][i]=edge[np.ix_(order,order)]
        row['exported_to_physical']=order.tolist()
    pack['meta']=json.dumps(rows)
    return pack
