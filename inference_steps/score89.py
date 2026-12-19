from pathlib import Path
import numpy as np,torch,ce,time

from ce import gpu,log
b=ce.out;s=b.parent/'39_joint_aspect/expand72/search78'
with np.load('base_scores.npz') as data:
 v=data['scores']
 c=data['c']
def take(x,k):return np.take_along_axis(x,k,1)
def score():
 dense=np.load('dense89.npz')['c'][20000:]
 bonus=np.zeros_like(v)
 for j in range(0,len(v),400):
  m=slice(j,j+400);mat=np.zeros((len(c[m]),50000),'f')
  np.put_along_axis(mat,dense[m],10/(10+np.arange(100))[None,:],1)
  bonus[m]=take(mat,c[m])
 score=v+.24*bonus
 ix=(-score).argsort(1,kind='stable')[:,9:11]
 active=np.where(-np.diff(take(score,ix),axis=1).ravel()<.15)[0]
 a=active.repeat(2);k=ix[active].ravel()
 old=np.load(s/'testel.npy')[a,k]
 if not Path('boundary.npz').exists():
  net=ce.build('electra');ce.load_model(net,'electra89.safetensors');net.eval()
  p=gpu(np.load(b/'products.npy'));q=gpu(np.load(b/'test_q.npy'))
  rows=gpu(a);cols=gpu(c[a,k]);lens=q.ne(0).sum(1)[rows]+p.ne(0).sum(1)[cols]+3
  order=lens.argsort(descending=True);sizes=lens[order].cpu().numpy()
  out=torch.empty(len(a),device='cuda')
  with torch.inference_mode():
   for j in range(0,len(a),96):
    h=order[j:j+96];out[h]=ce.logits(net,q[rows[h]],p[cols[h]],(int(sizes[j])+7)//8*8)
    if j%4800==0:log('boundary',j,len(a))
  np.savez('boundary.npz',a=a,k=k,sc=out.cpu().numpy())
if __name__=='__main__':score()
