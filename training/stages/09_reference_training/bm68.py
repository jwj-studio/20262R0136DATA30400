"""Exp68: review-to-review BM25 over the training review bank."""
from settings import *
import pandas as pd
z=data()
cat,t,_=utils.load_data(root/'data/project_release')
o=z['o']
qr=[{'reviews':[x['reviews'][j] for j in order[:3]]} for x,order in zip(t,o)]
refs=[' '.join(utils.clean_text(x['reviews'][j]['text']) for j in order[3:]) for x,order in zip(t,o)]
assert not z['collisions'].any()
def run(tag,items,full=False):
 m=utils.BM25Retriever(k1=4.,b=1.,title_weight=3,store_weight=2,stopwords=True).fit(items)
 m.fit_review_idf([qr[i] for i in fit])
 ids=[qr[i] for i in va]
 x=m.instance_query_matrix(ids,idf_power=.75)
 if full:
  a=np.vstack([(s@m.doc_matrix_T).toarray() for s in [x[i:i+100] for i in range(0,len(va),100)]])
  np.save('bmref.npy',a.astype(np.float32))
  return
 c,s=m.search_matrix(x,top_k=200,chunk=128)
 np.savez(tag+'.npz',c=c,s=s)
 print(tag,(c[:,:10]==gold[va,None]).any(1).mean(),flush=True)
if not Path('base68.npz').exists():run('base68',cat)
for i in range(2):
 tag='aug68_'+str(i)
 if Path(tag+'.npz').exists():continue
 items=cat.copy()
 for h in np.flatnonzero(z['mask'][i]):
  p0=gold[h]
  items[p0]=dict(cat[p0],description=cat[p0]['description']+' '+refs[h])
 run(tag,items)
rows=[]
for mode in ['base','warm','cold']:
 v=np.load('base68.npz')['c'].copy()
 if mode!='base':
  for i in range(2):
   a=(z['arm']==i) if mode=='warm' else (z['arm']!=i)
   v[a]=np.load(f'aug68_{i}.npz')['c'][a]
 y=v==gold[va,None]
 rows.append([mode,*[int(y[:,:k].any(1).sum()) for k in (1,10,50,200)]])
df=pd.DataFrame(rows,columns=['mode','R1','R10','R50','R200'])
print(df.to_string(index=False),flush=True);df.to_csv('results68.csv',index=False)
# Reference-only index, IDF fitted on training references only, queries never enter its vocabulary.
m=utils.BM25Retriever(k1=4.,b=1.,stopwords=True)
m.vectorizer.fit([refs[i] for i in fit])
m.tf=m.vectorizer.transform(refs).tocsr().astype(np.float32)
import scipy.sparse as sp
df=np.asarray((m.tf[fit]>0).sum(0)).ravel()
idf=np.log((len(fit)-df+.5)/(df+.5)+1).astype(np.float32)
length=np.asarray(m.tf.sum(1)).ravel()
rows=np.repeat(np.arange(len(length)),np.diff(m.tf.indptr))
norm=m.k1*(1-m.b+m.b*length[rows]/length[fit].mean())
v=m.tf.copy()
v.data=v.data*(m.k1+1)/(v.data+norm)
m.doc_matrix_T=(v@sp.diags(idf)).T.tocsr()
m.fit_review_idf([qr[i] for i in fit])
x=m.instance_query_matrix([qr[i] for i in va],idf_power=.75)
a=np.vstack([(x[i:i+100]@m.doc_matrix_T).toarray() for i in range(0,len(va),100)])
np.save('bmref.npy',a.astype(np.float32))
print('complete',flush=True)

