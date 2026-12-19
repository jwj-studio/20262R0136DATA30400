"""Exp71: RoBERTa review-pair scores."""
from settings import *
import torch
sys.path.insert(0,str(b.parent/'37_roberta'))
import model as m
from prep import build_salience_query_ce,AutoTokenizer,train
z=data()
@torch.inference_mode()
def run():
 m.load_model(m.net,str(m.path));m.net.eval()
 f=np.load('pool69.npz')
 base=f['base'];joint=f['joint']
 a=np.load('document70.npz')
 mat=np.full((len(va),50000),np.nan,np.float32)
 mat[a['rows'],a['items']]=a['scores']
 def selected(v,k):
  sc=take(mat,v)
  assert np.isfinite(sc).all()
  return take(v,(-sc).argsort(1)[:,:k])
 # Baseline keeps its own top 32, extension independently scores its top 12.
 chosen=np.stack([np.column_stack([selected(base,32),selected(v[:,80:],12)]) for v in joint])
 dr=[];di=[]
 for j in range(len(va)):
  docs=np.unique(chosen[:,j].ravel())
  dr.extend([j]*len(docs));di.extend(docs)
 dr=np.asarray(dr);di=np.asarray(di)
 tok=AutoTokenizer.from_pretrained(m.out/'base',local_files_only=True)
 text=[build_salience_query_ce({'reviews':[train[i]['reviews'][t] for t in z['o'][i,:3]]},215) for i in va]
 ids=tok(text,add_special_tokens=False,max_length=260,padding='max_length',truncation=True,return_tensors='np')['input_ids']
 m.Q[m.gpu(va)]=m.gpu(ids);m.ql[m.gpu(va)]=m.gpu((ids!=1).sum(1))
 m.log('roberta',len(dr))
 scores=[]
 for start in range(0,len(di),4800):
  rr=dr[start:start+4800];items=di[start:start+4800]
  path=Path(f'rob71_{start}.npz')
  if path.exists():
   h=np.load(path);assert np.array_equal(h['rr'],rr) and np.array_equal(h['items'],items)
   scores.append(h['s']);continue
  i=m.gpu(va[rr]);k=m.gpu(items)
  lens=m.ql[i]+m.pl[k]+4
  order=lens.argsort(descending=True);sizes=lens[order].cpu().numpy()
  y=torch.empty(len(i),device='cuda')
  for t in range(0,len(i),48):
   ix=order[t:t+48]
   y[ix]=m.logits(i[ix],k[ix],(int(sizes[t])+7)//8*8)
  s=y.cpu().numpy()
  assert np.isfinite(s).all()
  np.savez('robtemp.npz',rr=rr,items=items,s=s);Path('robtemp.npz').replace(path)
  scores.append(s);m.log('roberta',start+len(i),len(di))
 np.savez('roberta71.npz',rows=dr,items=di,chosen=chosen,scores=np.concatenate(scores))
 m.log('done')
run()
