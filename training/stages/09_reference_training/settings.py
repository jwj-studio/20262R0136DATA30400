"""Exp67: disjoint review split (three query reviews, two reference reviews) and shared helpers."""
from pathlib import Path
import numpy as np,utils,json,time,re,sys
d=Path(__file__).resolve().parents[1]
b=d.parent/'36_bert_electra_only'
root=d.parents[1]
p=np.load(b/'pool.npz')
fit,va,gold=p['fit'],p['va'],p['gold']
assert len(np.unique(gold[np.r_[fit,va]]))==20000
def top(x,k):
 cols=np.argpartition(-x,k-1,axis=1)[:,:k]
 return np.take_along_axis(cols,(-np.take_along_axis(x,cols,1)).argsort(1),1)
def take(x,j):return np.take_along_axis(x,j,1)
def split():
 from transformers import AutoTokenizer
 cat,t,test=utils.load_data(root/'data/project_release')
 tok=AutoTokenizer.from_pretrained(b/'bert',local_files_only=True)
 assert [cat[j]['item_id'] for j in gold]==[x['item_id'] for x in t]
 rng=np.random.default_rng(67)
 o=rng.random((len(t),5)).argsort(1)
 assert (np.sort(o,axis=1)==np.arange(5)).all()
 arm=rng.permutation(len(va))%2
 lines=[[utils.clean_text(q['reviews'][j]['text']) for j in order] for q,order in zip(t,o)]
 # Never use held-out query text to modify the training split.
 def norm(s):return ' '.join(s.lower().split())
 collisions=np.array([any(norm(a) and norm(a)==norm(b) for a in row[:3] for b in row[3:]) for row in lines])
 for row in lines:
  seen={norm(x) for x in row[:3]}
  for j in [3,4]:
   if norm(row[j]) in seen:row[j]=''
 print('duplicate within same product removed',collisions[fit].sum(),collisions[va].sum())
 def pack(k,start,end):
  out=np.zeros((len(t),k*(end-start)),np.int32)
  for j in range(0,len(t),512):
   batch=lines[j:j+512]
   toks=tok([s for row in batch for s in row[start:end]],truncation=True,max_length=k-1,add_special_tokens=False)['input_ids']
   for l in range(len(batch)):
    ids=sum([x+[102] for x in toks[l*(end-start):(l+1)*(end-start)] if x],[])
    if ids:out[j+l,:len(ids)-1]=ids[:-1]
  return out
 q=pack(100,0,3);r=pack(102,3,5)
 print('empty',sum(~q.any(1)),sum(~r.any(1)),'warm',sum(arm))
 mask=np.zeros((2,len(t)),bool);mask[:,fit]=True
 for i in range(2):mask[i,va[arm==i]]=True
 assert np.all(mask[:,va].sum(0)==1) and np.all(mask.sum(1)==19000)
 np.savez('split67.npz',o=o,arm=arm,mask=mask,q=q,r=r,va=va,fit=fit,gold=gold,collisions=collisions)
 Path('ready').write_text('ok')
def data():
 z=np.load('split67.npz')
 assert all(np.array_equal(z[k],v) for k,v in [('va',va),('fit',fit),('gold',gold)])
 return z
if __name__=='__main__':split()
