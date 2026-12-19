"""Exp40: multi-view dense retrieval for test queries."""
from learn import *
from transformers import AutoTokenizer
dest=out/'test'
dest.mkdir(exist_ok=True)
tok=AutoTokenizer.from_pretrained(src/'bert',local_files_only=True)
tok.truncation_side='left'
test=json.loads((data/'test_queries.json').read_bytes())
assert len(test)==19858
X=gpu(np.load(src/'dense_tokens.npz')['q'][20000:])
assert len(X)==len(test)
v=np.zeros((len(test),192),np.int32)
for start_i in range(0,len(test),512):
 pieces=tok([utils.clean_text(r['text']) for a in test[start_i:start_i+512] for r in a['reviews']],truncation=True,max_length=37,add_special_tokens=False)['input_ids']
 for j in range(0,len(pieces),5):
  row=[101]
  for u in pieces[j:j+5]:row.extend(u+[102])
  v[start_i+j//5,:len(row)]=row
tail=gpu(v)
@torch.inference_mode()
def run(mode,key):
 path=dest/(key+'.npz')
 if path.exists():
  assert np.load(path)['dense'].shape==(len(test),200)
  return
 net=Model(mode).cuda().eval()
 if mode!='base':load_model(net,str(out/f'{mode}.safetensors'))
 docs=[];slots=[]
 for x in P.split(128):
  a,h=net.encode(x);docs.append(a)
  if mode=='latent':slots.append(net.product(x,h)[0])
 D=torch.cat(docs)
 if mode=='latent':S=torch.cat(slots)
 if mode=='joint':db=[b.softmax(1).sqrt() for b in net.head(D).split(dims,1)]
 def score(x):
  a,h=net.encode(x);orig=a@D.T
  if mode=='base':return orig
  if mode=='joint':
   qa=[b.softmax(1).sqrt() for b in net.head(a).split(dims,1)]
   return orig+.05*(sum(z@b.T for z,b in zip(qa,db))*.25)
  q,mask=net.reviews(x,h)
  return (orig+match(q,mask,S))*.5
 res=[]
 for j in range(0,len(test),64):
  y=(score(X[j:j+64])+score(tail[j:j+64]))*.5
  assert torch.isfinite(y).all()
  res.append(y.topk(200,dim=1).indices.cpu().numpy().astype(np.int32))
  if j%2048==0:log(mode,j)
 tmp=path.with_suffix('.tmp.npz');np.savez(tmp,dense=np.vstack(res));tmp.replace(path)
for mode,key in [('base','base_avg'),('joint','joint_soft_avg'),('latent','latent_avg')]:
 run(mode,key);torch.cuda.empty_cache()
log('complete')
