"""Exp43: category-aware retrieval for test queries."""
from graph43 import *
@torch.inference_mode()
def main():
 path=save/'test_q.npy'
 if not path.exists():
  net=Model('base').cuda().eval()
  X=gpu(np.load(src/'dense_tokens.npz')['q'][20000:])
  q=torch.cat([net.encode(x)[0] for x in X.split(160)])
  assert len(q)==19858 and torch.isfinite(q).all()
  np.save(path,q.cpu().numpy())
 q=f32(np.load(path))
 data=np.load(out/'test/new.npz')
 assert np.array_equal(data['rows'],np.arange(20000,39858))
 def run(key):
  if key.startswith('res_'):
   raw=(out/'residual43.py').read_text(encoding='utf-8-sig')
   env=globals().copy()
   exec(raw.split('def run(')[0],env)
   model=env['Residual']().cuda()
  else:model=Branch().cuda()
  load_model(model,str(save/(key+'.safetensors')))
  model.eval()
  dual=key not in ('exp43','control')
  graph=key.startswith(('exp46','exp47','res_joint','res_graph'))
  nodes=model.graph(A if graph else I)[-500:]
  ad,bd=model.encode(doc);a,b=model.encode(q)
  pa=(18*bd@nodes.T).softmax(1).sqrt()
  qa=(18*b@nodes.T).softmax(1).sqrt()
  def score(u,p,v):
   answer=[]
   for j in range(0,len(v),256):
    vals=gpu(v[j:j+256])
    answer.append((u[j:j+256,None]*p[vals]).sum(-1))
   return torch.cat(answer)
  v=data['c']
  inst=score(a,ad,v);s=(inst+score(q,doc,v))*.5
  extra=[inst]
  if dual:
   cs=score(qa,pa,v);s+=.05*cs;extra.append(cs)
  return torch.stack([s,*extra],-1).cpu().numpy()
 for k in sys.argv[1:]:
  keys=[k+str(a) for a in [42,7,123]] if k.startswith('res_') else [k]
  feat=np.mean([run(name) for name in keys],0)
  assert np.isfinite(feat).all()
  np.save(save/(k+'_test.npy'),feat)
  log(k,feat.shape)
 log('complete')
main()
