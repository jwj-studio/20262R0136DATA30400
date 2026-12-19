"""Exp48: rerank Exp40 out-of-fold outputs with additional features."""
from pathlib import Path
import sys
d=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'val','alt']
src=(d/'rank40.py').read_text(encoding='utf-8-sig')
exec(compile(src.split(' for key,k,rich in settings:')[0],str(d/'rank40.py'),'exec'))
out=d/'category43'
base=np.vstack([feats(j,140,True) for j in batches])
ref=np.load(dest/'alt.npy')
def hit(s):return np.take_along_axis(labels,idx(s)[:,:10],1).any(1)
if not (hit(ref).sum()==1515): print('WARNING drift check rank48:11: differs from the original run', flush=True)
summary=[]
methods=['base','control','exp43','exp44','exp45a','exp45b','exp45c','exp46','exp47a','exp47b','exp47c']
def extra(key):
 with np.load(out/(key+'.npz')) as f:
  assert np.array_equal(f['rows'],rows) and np.array_equal(f['c'],c)
  s=f['features']
 return np.dstack((s,z(s)))
for key in methods+['all']:
 path=out/(key+'_oof.npy')
 if path.exists():scores=np.load(path)
 else:
  ext=extra(key) if key!='all' else np.dstack([extra(name) for name in ['base','exp43','exp44','exp45b','exp46','exp47b']])
  x=np.dstack((base,ext)).astype(np.float32)
  def X(a):return x[a].reshape(-1,x.shape[-1])
  scores=[]
  for seed in seeds:
   s=np.zeros_like(labels,dtype=np.float32)
   for i,(tr,ev) in enumerate(folds):
    model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=seed+i,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=6)
    model.fit(X(tr),labels[tr].ravel(),group=[140]*len(tr))
    s[ev]=model.booster_.predict(X(ev)).reshape(-1,140)
   scores.append(s)
  scores=np.stack(scores);np.save(path,scores)
 for suffix,zs in [('',scores.mean(0)),('_mix',(ref+scores.mean(0))/2)]:
  delta=hit(zs).astype(int)-hit(ref)
  w,l=sum(delta>0),sum(delta<0)
  summary.append([key+suffix,hit(zs).sum(),hit(zs).mean(),w,l,w-l,binomtest(w,w+l).pvalue if w+l else 1,[int(delta[t].sum()) for _,t in folds],[int(hit(a).sum()) for a in scores]])
  print(summary[-1],flush=True)
 pd.DataFrame(summary,columns='method hits R10 gain loss net p folds seed_hits_before_mix'.split()).to_csv(out/'rerank.csv',index=False)
print('complete')
