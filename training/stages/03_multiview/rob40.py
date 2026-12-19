"""Exp40: RoBERTa scores for the multi-view candidate pool."""
from pathlib import Path
import sys
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'37_roberta'))
import model as m
import numpy as np,torch
part=sys.argv[1]
dest=d/part
f=np.load(dest/'new.npz')
rows,c=f['rows'],f['c'][:,100:]
def z(x):return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1e-6)
@m.torch.inference_mode()
def run():
 m.load_model(m.net,str(m.path));m.net.eval()
 key=m.sha(m.path)
 for j in range(0,len(rows),100):
  path=dest/f'scores/rob{j}.npz'
  r=rows[j:j+100];p=c[j:j+100]
  with np.load(dest/f'scores/electra{j}.npz') as a:
   assert np.array_equal(a['c'],p)
   e=a['y']
  s=.65*z(e[:,:,:3].max(2))+.20*z(e[:,:,0])+.15*z(1/(f['rank'][j:j+100,100:,-1].astype(float)+60))
  flag=(-s).argsort(1,kind='stable').argsort(1)<20
  if path.exists():
   with np.load(path) as a:assert a['sha'].item()==key and np.array_equal(a['c'],p) and np.array_equal(a['flag'],flag)
   continue
  i,k=m.gpu(np.repeat(r,20)),m.gpu(p[flag])
  lens=m.ql[i]+m.pl[k]+4
  order=lens.argsort(descending=True);sizes=lens[order].cpu().numpy()
  y=torch.empty(len(i),device='cuda')
  for t in range(0,len(i),48):
   ix=order[t:t+48]
   y[ix]=m.logits(i[ix],k[ix],(int(sizes[t])+7)//8*8)
  a=np.zeros(p.shape,np.float32);a[flag]=y.cpu().numpy()
  assert np.isfinite(a).all()
  tmp=path.with_suffix('.tmp.npz')
  np.savez(tmp,sha=key,c=p,flag=flag,s=a)
  tmp.replace(path);m.log(part,j+len(r))
run()
