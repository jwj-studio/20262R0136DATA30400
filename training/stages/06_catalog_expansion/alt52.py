"""Exp52: RoBERTa scores for the candidates added by the expanded pool."""
from pathlib import Path
import sys
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'37_roberta'))
import model as m
from transformers import AutoTokenizer
import numpy as np,torch
part=sys.argv[1]
dest=d/'expand52'/part
f=np.load(dest/'new.npz')
rows,c=f['rows'],f['c'][:,140:]
import re,html
from utils import load_data
def clean_text(s):return re.sub('<[^>]+>',' ',html.unescape(s or ''))
cat,train,test=load_data(d.parents[1]/'data/project_release')
tok=AutoTokenizer.from_pretrained(m.out/'base',local_files_only=True)
allq=train+test
@torch.inference_mode()
def run():
 m.load_model(m.net,str(m.path));m.net.eval()
 key=m.sha(m.path)
 for j in range(0,len(rows),100):
  path=dest/f'scores/alt{j}.npz'
  r=rows[j:j+100];p=c[j:j+100]
  if path.exists():
   with np.load(path) as a:assert a['sha'].item()==key and np.array_equal(a['c'],p)
   continue
  off=j+(0 if part=='val' else 2000)
  es=[];rs=[];flags=[]
  for base,root,num,s in [(dest,dest,j,slice(None))]:
   with np.load(base/f'scores/electra{num}.npz') as a,np.load(root/f'scores/rob{num}.npz') as b:
    assert np.array_equal(a['c'],p[:,s]) and np.array_equal(b['c'],p[:,s])
    es.append(a['y'][:,:,:3].max(2));rs.append(b['s']);flags.append(b['flag'])
  el=np.hstack(es);rob=np.hstack(rs);known=np.hstack(flags).astype(bool)
  def rank(x):return (-x.reshape(-1,20)).argsort(1,kind='stable').argsort(1).reshape(x.shape)
  score=1/(10+rank(el))+np.where(known,1/(10+rank(np.where(known,rob,-np.inf))),0)
  flag=rank(score)<3
  q=np.full((len(r),260),1,np.int32)
  for n,row in enumerate(r):
   pieces=[clean_text(v['text']) for v in allq[row]['reviews']]
   lines=[x.split() for x in pieces]
   text=' | '.join(' '.join(x if len(x)<=38 else x[:19]+x[-19:]) for x in lines)
   ids=tok(text,add_special_tokens=False,max_length=260,truncation=True)['input_ids']
   q[n,:len(ids)]=ids
  m.Q[m.gpu(r)]=m.gpu(q);m.ql[m.gpu(r)]=m.gpu((q!=1).sum(1))
  i,k=m.gpu(np.repeat(r,9)),m.gpu(p[flag])
  lens=m.ql[i]+m.pl[k]+4
  order=lens.argsort(descending=True);sizes=lens[order].cpu().numpy()
  y=torch.empty(len(i),device='cuda')
  for t in range(0,len(i),48):
   ix=order[t:t+48]
   y[ix]=m.logits(i[ix],k[ix],(int(sizes[t])+7)//8*8)
  a=np.zeros(p.shape,np.float32);a[flag]=y.cpu().numpy()
  assert np.isfinite(a).all()
  tmp=path.with_suffix('.tmp.npz')
  np.savez(tmp,sha=key,c=p,flag=flag,s=a)
  tmp.replace(path);m.log(part,j+len(r))
run()

