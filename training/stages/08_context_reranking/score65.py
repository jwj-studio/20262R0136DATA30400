"""Exp65: RoBERTa scores on candidate-specific contexts."""
from pathlib import Path
import numpy as np,sys,torch
d=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(d.parent/'37_roberta'))
import model as m
@torch.inference_mode()
def run(part):
 m.load_model(m.net,str(m.path));m.net.eval()
 z=np.load(part+'65_inputs.npz')
 x=m.gpu(z['x']);size=(x!=1).sum(1)
 assert (x[:,0]==0).all() and (size<=512).all()
 dest=Path(part+'65out')
 dest.mkdir(exist_ok=True)
 for start in range(0,len(x),4800):
  path=dest/f'{start}.npz'
  ids=z['ids'][start:start+4800]
  if path.exists():
   with np.load(path) as old:assert np.array_equal(ids,old['ids'])
   continue
  h=x[start:start+4800]
  idx=size[start:start+4800].argsort(descending=True)
  lengths=size[start:start+4800][idx].cpu().numpy()
  v=torch.empty(len(h),device='cuda')
  for j in range(0,len(h),48):
   i=idx[j:j+48]
   a=h[i,:(int(lengths[j])+7)//8*8]
   with torch.autocast('cuda',dtype=torch.bfloat16):
    v[i]=m.net(input_ids=a,attention_mask=(a!=1).long()).logits.flatten().float()
  y=v.cpu().numpy()
  assert np.isfinite(y).all()
  np.savez(dest/'temp.npz',y=y,ids=ids)
  (dest/'temp.npz').replace(path)
  m.log(part,start+len(h),len(x))
 out=np.concatenate([np.load(dest/f'{j}.npz')['y'] for j in range(0,len(x),4800)])
 assert len(out)==len(x)
 np.save(part+'65.npy',out)
 m.log('done')
run(sys.argv[1])
