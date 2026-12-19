"""Exp36: score validation or test candidates with a trained ELECTRA or BERT cross-encoder."""
from ce import *
tag=sys.argv[1]
net=build(tag)
path=out/(tag+'_ce.safetensors')
load_model(net,str(path))
net.eval()
digest=sha(path)
pool=np.load(out/'pool.npz')
P=gpu(np.load(out/'products.npy'))
Q=gpu(np.vstack([np.load(out/'train_q.npy'),np.load(out/'test_q.npy')]))
rows=np.r_[pool['va'],np.arange(20000,len(Q))]
c=pool['c'][rows,:100]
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
dest=out/'scores';dest.mkdir(exist_ok=True)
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
        view=out/f'views/{start}.npz'
        with np.load(view) as f:
            assert np.array_equal(f['c'],v) and np.array_equal(f['rows'],r)
            a,b=f['qi'],f['bi']
            p=P[gpu(v.ravel())]
            orig=infer(Q[gpu(np.repeat(r,100))],p)
            review=orig.copy()
            review[a]=infer(gpu(f['qq'].astype(np.int32)),p[gpu(a)])
            both=review.copy()
            both[b]=infer(gpu(f['bq'].astype(np.int32)),gpu(f['bp'].astype(np.int32)))
            flag=np.zeros_like(orig);flag[a]=1
            dual=np.zeros_like(orig);dual[b]=1
            y=np.stack([orig,review,both,flag,dual],1).reshape(len(r),100,5)
        np.savez(tmp,sha=digest,c=v,y=y)
    else:
        with np.load(dest/f'electra{start}.npz') as f:
            assert np.array_equal(f['c'],v)
            el=f['y'][:,:,:3]
        # Label-free shortlist to keep the validation folds independent of selection.
        s=.65*z(el.max(2))+.20*z(el[:,:,0])+.15*z(pool['s'][r,:100])
        pos=(-s).argsort(1,kind='stable')[:,:50]
        sel=np.take_along_axis(v,pos,1)
        bert=infer(Q[gpu(np.repeat(r,50))],P[gpu(sel.ravel())]).reshape(len(r),50)
        y=np.broadcast_to(bert.min(1,keepdims=True)-1,v.shape).copy()
        flag=np.zeros_like(y)
        np.put_along_axis(y,pos,bert,1);np.put_along_axis(flag,pos,1,1)
        np.savez(tmp,sha=digest,c=v,y=np.stack([y,flag],2))
    tmp.replace(save)
    log(tag,start+len(v),'/',hi)
log('done')
