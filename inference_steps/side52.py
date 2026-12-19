"""Exp52: attribute and category side features for added candidates."""
import sys,numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
part=sys.argv[1];dest=d/'expand52'/part
cache=np.load(dest/'new.npz');c,rows=cache['c'],cache['rows']
if sys.argv[2]=='attr':
 import attr51 as a,lightgbm as lgb
 docs,idf=a.prepare()
 mod=lgb.Booster(model_str=(a.w/'attr.txt').read_text(encoding='utf8'))
 scores=[];qs=a.train+a.test
 for j in range(0,len(rows),500):
  z=[]
  for r,v in zip(rows[j:j+500],c[j:j+500]):
   q=a.query(qs[r]);z.append([a.row(q,docs[i],idf)[:28] for i in v])
  scores.append(mod.predict(np.array(z,dtype=np.float32).reshape(-1,28),num_threads=4).reshape(-1,200).astype(np.float32))
  a.log(part,j)
 np.save(dest/'attrs.npy',np.vstack(scores))
else:
 c=c[:,140:]
 from graph43 import Branch,load_model,save,qry,doc,gpu,torch,f32
 with torch.inference_mode():
  q=qry[gpu(rows)] if part=='val' else f32(np.load(save/'test_q.npy'))
  net=Branch().cuda().eval()
  load_model(net,str(save/'exp43.safetensors'))
  a=net.encode(q)[0];b=net.encode(doc)[0]
  def score(u,p):
   return torch.cat([(u[j:j+64,None]*p[gpu(c[j:j+64])]).sum(-1) for j in range(0,len(c),64)])
  ins=score(a,b);s=.5*(score(q,doc)+ins)
  np.save(dest/'ex43.npy',torch.stack((s,ins),2).cpu().numpy())
print('complete')
