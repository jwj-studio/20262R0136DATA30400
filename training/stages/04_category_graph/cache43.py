"""Exp43: cache base BERT product and query embeddings for the category experiments."""
from learn import *
save=out/'category43';save.mkdir(exist_ok=True)
@torch.inference_mode()
def cache():
 net=Model('base').cuda().eval()
 for tag,X in [('p',P),('q',Q)]:
  z=[]
  for j,x in enumerate(X.split(160)):
   z.append(net.encode(x)[0].cpu())
   if j%64==0:log(tag,len(z)*160)
  a=torch.cat(z).numpy()
  assert np.isfinite(a).all()
  np.save(save/(tag+'.npy'),a)
 log('complete')
cache()
