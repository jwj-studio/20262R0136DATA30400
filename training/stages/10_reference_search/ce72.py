"""Exp72: cross-encoder scores between test reviews and retrieved training reviews."""
from settings import *
import torch,ce
import os
here=Path(__file__).resolve().parent
os.chdir(d/'warm67')
from ce70 import infer,net0,gpu
os.chdir(here)
def waiting(part):
 start=time.monotonic()
 while not Path(part+'pool.npz').exists():
  if time.monotonic()-start>900 or 'Traceback' in Path('retrieve.log').read_text(encoding='utf-8-sig',errors='ignore'):raise RuntimeError('retrieval failed')
  time.sleep(5)
def run(part,net,ref):
 waiting(part)
 dest=Path(part+('ref' if ref else 'el'))
 dest.mkdir(exist_ok=True)
 pool=np.load(part+'pool.npz')
 c=pool['c'];rid=pool['rid']
 if ref:
  q=gpu(np.load('test72q.npy') if part=='test' else np.load('train72q.npy')[va]);r=gpu(np.load('ref72.npy'))
  rr,col=np.nonzero((rid>=0)&(np.arange(28)>=5))
  items=rid[rr,col];k=320
 else:
  q=gpu(np.load(b/'test_q.npy') if part=='test' else np.load(b/'train_q.npy')[va]);r=gpu(np.load(b/'products.npy'))
  rr,col=np.nonzero(np.broadcast_to(np.arange(28)>=20,c.shape))
  items=c[rr,col];k=512
 scores=np.full(c.shape,np.nan,np.float32)
 for j in range(0,len(rr),12000):
  rows=rr[j:j+12000];u=items[j:j+12000];h=col[j:j+12000]
  path=dest/f'{j}.npz'
  if path.exists():
   old=np.load(path)
   assert np.array_equal(rows,old['rows']) and np.array_equal(u,old['u']) and np.array_equal(h,old['h'])
   v=old['v']
  else:
   v=infer(net,q,r,rows,u,k)
   np.savez(dest/'partial.npz',v=v,rows=rows,u=u,h=h)
   (dest/'partial.npz').replace(path)
  scores[rows,h]=v
  ce.log(dest,j+len(rows),len(rr))
 assert np.isfinite(scores[rr,col]).all()
 np.save(str(dest)+'.npy',scores)
if __name__=='__main__':
 net=net0()
 for part in ['val','test']:run(part,net,False)
 ce.load_model(net,str(d/'warm67/review70_1.safetensors'))
 for part in ['val','test']:run(part,net,True)
 ce.log('done')

