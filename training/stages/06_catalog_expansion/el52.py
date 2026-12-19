"""Exp52: ELECTRA cross-encoder scores for the category-expanded candidate pool."""
from pathlib import Path
import sys,numpy as np
d=Path(__file__).resolve().parent
b=d.parent/'36_bert_electra_only'
sys.path.insert(0,str(b))
dest40=d/'expand52'/sys.argv[1]
new40=np.load(dest40/'new.npz')
from ce import *
tag='electra'
net=build(tag)
path=out/(tag+'_ce.safetensors')
load_model(net,str(path))
net.eval()
digest=sha(path)
pool=np.load(out/'pool.npz')
P=gpu(np.load(out/'products.npy'))
Q=gpu(np.vstack([np.load(out/'train_q.npy'),np.load(out/'test_q.npy')]))
rows=np.r_[pool['va'],np.arange(20000,len(Q))]
rows=new40['rows'];c=new40['c'][:,140:]
@torch.inference_mode()
def infer(q,p):
    lens=q.ne(0).sum(1)+p.ne(0).sum(1)+3
    order=lens.argsort(descending=True)
    sizes=lens[order].cpu().numpy()
    y=torch.empty(len(q),device='cuda')
    for j in range(0,len(q),96):
        z=order[j:j+96]
        y[z]=logits(net,q[z],p[z],(int(sizes[j])+7)//8*8)
    a=y.cpu().numpy()
    assert np.isfinite(a).all()
    return a
def z(x):return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1e-6)
dest=dest40/'scores';dest.mkdir(exist_ok=True)
mode=sys.argv[2] if len(sys.argv)>2 else 'all'
lo=2000 if mode=='test' else 0
hi=2000 if mode=='val' else len(c)
for start in range(lo,hi,100):
    v=c[start:start+100]
    r=rows[start:start+100]
    save=dest/f'{tag}{start}.npz'
    if save.exists():
        with np.load(save) as m:
            assert np.array_equal(m['c'],v) and m['sha'].item()==digest
        continue
    tmp=save.with_suffix('.tmp.npz')
    if tag=='electra':
        view=dest40/f'views/{start}.npz'
        with np.load(view) as f:
            assert np.array_equal(f['c'],v) and np.array_equal(f['rows'],r)
            a,b=f['qi'],f['bi']
            p=P[gpu(v.ravel())]
            orig=infer(Q[gpu(np.repeat(r,60))],p)
            review=orig.copy()
            if len(a):review[a]=infer(gpu(f['qq'].astype(np.int32)),p[gpu(a)])
            both=review.copy()
            if len(b):both[b]=infer(gpu(f['bq'].astype(np.int32)),gpu(f['bp'].astype(np.int32)))
            flag=np.zeros_like(orig);flag[a]=1
            dual=np.zeros_like(orig);dual[b]=1
            y=np.stack([orig,review,both,flag,dual],1).reshape(len(r),60,5)
        np.savez(tmp,sha=digest,c=v,y=y)
    tmp.replace(save)
    log(tag,start+len(v),'/',hi)
