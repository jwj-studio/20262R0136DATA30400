"""Encode test reviews and documents using the stored projection."""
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
  if part=='train':
   np.save(w/'train_ids.npy',x.cpu().numpy().astype(np.int32))
   continue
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
