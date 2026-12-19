"""Exp55: cache per-review token ids and embeddings for review-level matching."""
from learn import *
from transformers import AutoTokenizer
w=out/'review55';w.mkdir(exist_ok=True)
tok=AutoTokenizer.from_pretrained(src/'bert',local_files_only=True)
@torch.inference_mode()
def run():
 model=Model('base').cuda().eval()
 for part in sys.argv[1:]:
  if part=='doc':x=P
  else:
   items=T if part=='train' else json.loads((data/'test_queries.json').read_bytes())
   ids=[]
   for j in range(0,len(items),256):
    texts=[utils.clean_text(r['text']) for row in items[j:j+256] for r in row['reviews']]
    ids.append(tok(texts,truncation=True,padding='max_length',max_length=64,return_tensors='np')['input_ids'].astype(np.int32))
   x=gpu(np.vstack(ids));assert len(x)==len(items)*5
  if part=='train' and not (w/'pca.npz').exists():
   ids=gpu(np.random.default_rng(55).choice(fit,512,replace=False))
   samples=[]
   for X in [P[truth] for truth in [gpu(gold)[ids]]]+[x[5*ids+torch.arange(len(ids),device='cuda')%5]]:
    for batch in X.split(128):
     h=model.encode(batch)[1];samples.append(h[(batch>0)&(batch!=101)&(batch!=102)])
   z=torch.cat(samples);mu=z.mean(0);z-=mu
   eig,U=torch.linalg.eigh(z.T@z)
   log('PCA',float(eig[-128:].sum()/eig.sum()))
   np.savez(w/'pca.npz',mu=mu.cpu().numpy(),U=U[:,-128:].cpu().numpy())
  pc=np.load(w/'pca.npz');mu=torch.tensor(pc['mu'],device='cuda');u=torch.tensor(pc['U'],device='cuda')
  np.save(w/f'{part}_ids.npy',x.cpu().numpy().astype(np.int32))
  vec=np.lib.format.open_memmap(w/f'{part}_tok.npy',mode='w+',dtype=np.float16,shape=(*x.shape,128))
  pooled=[]
  bs=160 if part=='doc' else 480
  for j in range(0,len(x),bs):
   a=x[j:j+bs];v,h=model.encode(a)
   pooled.append(v.cpu().numpy())
   mask=(a>0)&(a!=101)&(a!=102)
   vec[j:j+len(a)]=(F.normalize((h-mu)@u,dim=-1)*mask.unsqueeze(-1)).half().cpu().numpy()
   if j%(bs*50)==0:log(part,j,len(x))
  vec.flush();del vec
  np.save(w/f'{part}_vec.npy',np.vstack(pooled))
  log('done',part)
run()
