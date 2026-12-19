"""Exp48: write submissions from the Exp48 rankers."""
import sys
from pathlib import Path
d=Path(__file__).resolve().parent
out=d/'category43'
keys=sys.argv[1:]
src=(d/'rank40.py').read_text(encoding='utf-8-sig')
def setup(part):
 sys.argv=['submit48',part,'alt']
 env=globals().copy()
 exec(compile(src.split(' for key,k,rich in settings:')[0],'rank40','exec'),env)
 return env
val=setup('val')
import numpy as np,pandas as pd,lightgbm as lgb,hashlib
f=np.vstack([val['feats'](j,140,True) for j in val['batches']])
labels=val['labels'];folds=val['folds'];seeds=val['seeds']
test=setup('test');c=test['c'];utils=test['utils']
catalog,train,queries=utils.load_data(d.parents[1]/'data/project_release')
ids=[v['item_id'] for v in catalog]
assert len(queries)==len(c)==19858 and np.array_equal(test['rows'],np.arange(20000,39858))
def ext(key,part):
 def read(name):
  a=np.load(out/(name+'.npz'))['features'] if part=='val' else np.load(out/(name+'_test.npy'))
  return np.dstack((a,val['z'](a)))
 return read(key) if key!='all' else np.dstack([read(u) for u in ['base','exp43','exp44','exp45b','exp46','exp47b']])
for key in keys:
 x=np.dstack([f,ext(key,'val')]).astype(np.float32);mm=[]
 def X(a):return x[a].reshape(-1,x.shape[-1])
 expected=np.load(out/(key+'_oof.npy'))
 for t,seed in enumerate(seeds):
  for i,(tr,ev) in enumerate(folds):
   model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=seed+i,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=6)
   model.fit(X(tr),labels[tr].ravel(),group=[140]*len(tr))
   assert np.allclose(model.booster_.predict(X(ev)).reshape(-1,140),expected[t,ev],atol=1e-6)
   mm.append(model.booster_)
 print('OOF matched',key,flush=True)
 extra=ext(key,'test')
 scores=[]
 for j in test['batches']:
  feat=np.dstack([test['feats'](j,140,True),extra[j:j+100]]).astype(np.float32)
  a=feat.reshape(-1,feat.shape[-1])
  scores.append(np.mean([m.predict(a,num_threads=6) for m in mm],0).reshape(-1,140))
 s=np.vstack(scores)
 assert s.shape==c.shape and np.isfinite(s).all()
 np.save(out/(key+'_final.npy'),s)
 for suffix,arr in [('',s),('_mix',(s+np.load(d/'test/alt.npy'))*.5)]:
  top=np.take_along_axis(c,(-arr).argsort(1,kind='stable')[:,:10],1)
  path=out/f'submission_48_{key}{suffix}.csv'
  utils.write_submission(path,queries,top,ids)
  utils.check_submission(path,queries,set(ids))
  df=pd.read_csv(path,dtype=str,keep_default_na=False)
  assert np.array_equal(df.to_numpy()[:,1:],np.array(ids)[top])
  print(path.name,len(df),hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
print('complete')
