"""Exp75 frozen review-pair RoBERTa scorer."""
from settings import *
import torch,os
from torch.nn import functional as F
sys.path.insert(0,str(b.parent/'37_roberta'))
import model as m
w=d/'expand72'
t=np.load('train75ids.npy')
net=m.net
def block(a,k):
 v=a[:,:,:k]
 z=np.concatenate([v,np.full((*v.shape[:2],1),2)],2).reshape(len(v),-1)
 z=take(z,(z==1).argsort(1,kind='stable'))
 out=np.full((len(z),126),1,np.int32)
 out[:,:z.shape[1]]=z
 out[np.arange(len(out)),(out!=1).sum(1)-1]=1
 return m.gpu(out)
def logit(a,h,k=256):
 pos=torch.arange(k,device='cuda')[None]
 mid=a.ne(1).sum(1,keepdim=True)+1;end=mid+h.ne(1).sum(1,keepdim=True)+2
 v=torch.where(pos<mid,a[:,(pos[0]-1).clamp(0,125)],h.gather(1,(pos-mid-2).clamp(0,125)))
 v=torch.where(pos==0,0,torch.where((pos==mid)|(pos==mid+1)|(pos==end),2,torch.where(pos>end,1,v)))
 with torch.autocast('cuda',dtype=torch.bfloat16):
  return net(input_ids=v,attention_mask=(pos<=end).long()).logits.flatten().float()
@torch.inference_mode()
def apply(tag,q,r):
 net.eval()
 z=np.load(w/(tag+'pool.npz'))
 ids=z['rid'][:,5:]
 rr,cc=np.nonzero(ids>=0)
 ref=ids[rr,cc]
 if tag=='val':assert np.isin(ref,fit).all()
 assert np.array_equal(gold[ref],z['c'][:,5:][rr,cc])
 path=Path('scores75');path.mkdir(exist_ok=True)
 out=np.full(ids.shape,np.nan,np.float32)
 for j in range(0,len(rr),6400):
  dest=path/f'{tag}_{j}.npz'
  s=slice(j,j+6400)
  if dest.exists():
   old=np.load(dest)
   assert np.array_equal(old['rr'],rr[s]) and np.array_equal(old['ref'],ref[s])
   v=old['v']
  else:
   a=q[m.gpu(rr[s])];b0=r[m.gpu(ref[s])]
   lens=a.ne(1).sum(1)+b0.ne(1).sum(1)+4
   perm=lens.argsort(descending=True);k=lens[perm].cpu().numpy()
   assert k[0]<=256
   y=torch.empty(len(a),device='cuda')
   for l in range(0,len(a),64):
    ii=perm[l:l+64]
    y[ii]=logit(a[ii],b0[ii],(int(k[l])+7)//8*8)
   v=y.cpu().numpy()
   assert np.isfinite(v).all()
   np.savez(path/'partial.npz',rr=rr[s],ref=ref[s],v=v)
   (path/'partial.npz').replace(dest)
  out[rr[s],cc[s]]=v
  m.log(tag,j+len(v),len(rr))
 assert np.array_equal(np.isfinite(out),ids>=0)
 np.save('review75_'+tag+'.npy',out)
if __name__=='__main__':
 m.load_model(net,'review75.safetensors')
 full=block(t,24)

 apply('test',block(np.load('test75ids.npy'),24),full)
 m.log('complete')
