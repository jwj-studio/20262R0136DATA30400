"""Exp72: RoBERTa document scores for the 28-candidate pool."""
from proxy72 import *
import torch
sys.path.insert(0,str(b.parent/'37_roberta'))
import model as m
@torch.inference_mode()
def run(tag):
 proxy=tag.startswith('proxy')
 if not proxy:oldscores(tag)
 c=np.load(tag+'pool.npz')['c']
 el=np.load(tag+('el.npy' if proxy else 'alldoc.npy'))
 ro=np.load(tag+'initial.npy')
 sel=20+order(el[:,20:])[:,:3]
 need=np.zeros_like(el,bool);need[:,5:20]=True
 np.put_along_axis(need,sel,True,axis=1)
 ro[~need]=np.nan
 rr,cc=np.nonzero(need&~np.isfinite(ro))
 rows=va[rr] if tag!='test' else 20000+rr
 h=c[rr,cc]
 m.log(tag,len(rr))
 for j in range(0,len(rr),4800):
  sub=slice(j,j+4800)
  path=Path(tag+f'rob{j}.npz')
  if path.exists():
   z=np.load(path);assert np.array_equal(z['rows'],rows[sub]) and np.array_equal(z['h'],h[sub])
   v=z['v']
  else:
   i=m.gpu(rows[sub]);k=m.gpu(h[sub]);lens=m.ql[i]+m.pl[k]+4
   ix=lens.argsort(descending=True);sizes=lens[ix].cpu().numpy()
   y=torch.empty(len(i),device='cuda')
   for t in range(0,len(i),48):
    r=ix[t:t+48]
    y[r]=m.logits(i[r],k[r],(int(sizes[t])+7)//8*8)
   v=y.cpu().numpy()
   np.savez('tmp72rob.npz',v=v,rows=rows[sub],h=h[sub]);Path('tmp72rob.npz').replace(path)
  ro[rr[sub],cc[sub]]=v
  m.log(tag,j+len(v),len(rr))
 assert np.array_equal(np.isfinite(ro),need)
 np.save(tag+'rob.npy',ro)
m.load_model(m.net,str(m.path));m.net.eval()
for tag in ['val','test']:
 if tag in sys.argv:run(tag)
if 'proxy' in sys.argv:
 from prep import build_salience_query_ce,AutoTokenizer,train
 tok=AutoTokenizer.from_pretrained(m.out/'base',local_files_only=True)
 z=np.load(u/'split67.npz')
 text=[build_salience_query_ce({'reviews':[train[i]['reviews'][t] for t in z['o'][i,:3]]},215) for i in va]
 ids=tok(text,add_special_tokens=False,max_length=260,padding='max_length',truncation=True,return_tensors='np')['input_ids']
 m.Q[m.gpu(va)]=m.gpu(ids);m.ql[m.gpu(va)]=m.gpu((ids!=1).sum(1))
 for i in range(2):run(f'proxy{i}')
m.log('done')
