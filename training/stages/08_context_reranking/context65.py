"""Exp65: candidate-specific review context selection for RoBERTa rescoring."""
from compare57 import *
from collections import Counter
from functools import lru_cache
import math,re,html,sys,utils,time
from transformers import AutoTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
def layout(part):
 f=np.load(d/'expand52'/part/'scored.npz')
 cc=f['c'][:,:160]
 if part=='val':
  assert np.array_equal(cc,c)
  need=np.zeros_like(c,bool)
  np.put_along_axis(need,ix[:,5:20],True,axis=1)
  for i in range(5):
   q=np.load(f'nested{i}.npz')
   need[q['learn'][:,None],order(q['s'])[:,5:20]]=True
  return cc,need,va
 ss=f['scores'][:,:160]+.2*np.load(w/'test_mean55.npy')
 need=np.zeros_like(cc,bool)
 np.put_along_axis(need,order(ss)[:,5:20],True,axis=1)
 return cc,need,np.arange(len(cc))
def clean(txt):
 t=re.sub(r'\[\[ASIN:[^\s]+\s+([^\]]+)\]\]',r'\1',html.unescape(txt or ''))
 return ' '.join(re.sub(r'<[^>]*>|\[\[.*?\]\]',' ',t).split())
def terms(txt):
 return set(re.findall(r'[a-z0-9]{3,}',txt.lower()))-ENGLISH_STOP_WORDS
def chunks(txt,k):
 words=txt.split()
 seq=[' '.join(words[i:i+k]) for i in range(0,len(words),k)]
 return [(u,terms(u)) for u in seq]
def generate(part):
 clock=time.monotonic()
 cc,need,rows=layout(part)
 cat,t,test=utils.load_data(d.parents[1]/'data/project_release')
 qs=t if part=='val' else test
 tok=AutoTokenizer.from_pretrained(d.parent/'37_roberta/base',local_files_only=True)
 cnt=Counter()
 for item in cat:cnt.update(terms(utils.product_text(item)))
 idf={term:min(9,math.log(50001/(n+1)))**2 for term,n in cnt.items()}
 @lru_cache(40000)
 def product(j):
  v=cat[j]
  title=' | '.join(h+clean(v[k]) for k,h in [('store','Store: '),('title','Title: ')] if v[k])
  body=chunks(' '.join(clean(v[k]) for k in ['features','description']),32)
  return title,body,terms(title).union(*(a for _,a in body))
 def select(seq,ref,limit):
  def score(i):
   w=seq[i][1]&ref
   return sum(idf.get(k,0.) for k in sorted(w))+.1/(1+i)
  return ' '.join(seq[i][0] for i in sorted(sorted(range(len(seq)),key=score,reverse=True)[:limit]))
 ri,ci=np.nonzero(need)
 print('pairs',len(ri),flush=True)
 xx=np.full((len(ri),512),1,dtype=np.int32)
 for begin in range(0,len(rows),100):
  lo,hi=np.searchsorted(ri,[begin,begin+100])
  qtext=[];ptext=[];last=-1
  for h,j in zip(ri[lo:hi],ci[lo:hi]):
   if h!=last:
    rv=[chunks(clean(x['text']),20) for x in qs[rows[h]]['reviews']]
    words=set().union(*(u for review in rv for _,u in review));last=h
   title,body,pwords=product(cc[h,j])
   # keep each review represented, choose context using only the candidate and raw review
   qtext.append(' | '.join(select(a,pwords,2) for a in rv))
   selected=select(body,words,4)
   ptext.append(title+(' | Features: '+selected if selected else ''))
  qid=tok(qtext,add_special_tokens=False,truncation=True,max_length=288)['input_ids']
  pid=tok(ptext,add_special_tokens=False,truncation=True,max_length=220)['input_ids']
  for i,(a,h) in enumerate(zip(qid,pid),lo):
   xx[i,:len(a)+len(h)+4]=[0]+a+[2,2]+h+[2]
  if begin%500==0:print(begin,round(time.monotonic()-clock),flush=True)
 np.savez(part+'65_inputs.npz',x=xx,ri=ri,ci=ci,ids=cc[ri,ci])
 print('done',round(time.monotonic()-clock))
if __name__=='__main__':generate(sys.argv[1])

