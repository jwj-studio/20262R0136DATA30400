"""Exp52: category-GNN retrieval scores for test queries."""
from full49 import *
@torch.inference_mode()
def evaluate(key,part):
 path=out/'expand52'/part/'gnn.npy';path.parent.mkdir(exist_ok=True,parents=True)
 cache=np.load(out/part/'new.npz');rows,cc=cache['rows'],cache['c']
 if path.exists():
  assert np.load(path).shape==(len(rows),200)
  return
 model=Full(key).cuda().eval()
 if key!='base':load_model(model,str(work/f'{key}.safetensors'))
 def encode(x):
  u,i,logits=model(x)
  if logits is None:return (u,)
  return u,i,logits[:,-500:].softmax(1).sqrt()
 D=[torch.cat(t) for t in zip(*(encode(x) for x in P.split(128)))]
 X=Q if part=='val' else gpu(np.load(src/'dense_tokens.npz')['q'])
 if part=='val':assert np.array_equal(rows,va)
 else:assert np.array_equal(rows,np.arange(20000,39858))

 top=[]
 for j in range(0,len(rows),64):
  q=encode(X[gpu(rows[j:j+64])])
  u,i,h=[a@b.T for a,b in zip(q,D)]
  score=.5*(u+i)+.05*h
  top.append(score.topk(200,dim=1).indices.cpu().numpy().astype(np.int32))
  if j%2048==0:log('test',j)
 tmp=path.with_suffix('.tmp.npy');np.save(tmp,np.vstack(top));tmp.replace(path)
 log('complete')
evaluate('gnn','test')
