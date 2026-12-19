"""Exp61: nested out-of-fold ranks for context mining."""
from pathlib import Path
import sys,numpy as np,lightgbm as lgb
from sklearn.model_selection import KFold
from pathlib import Path
root=Path(__file__).resolve().parents[1]
src=root/'score52.py'
sys.argv=['score52','val']
ctx={'__file__':str(src)}
exec(compile(src.read_text(encoding='utf-8-sig').split('models={}')[0],str(src),'exec'),ctx)
c=ctx['c'][:,:160]
va=ctx['rows']
p=np.load(ctx['b']/'pool.npz')
assert np.array_equal(va,p['va'])
gold=p['gold'][va]
assert np.array_equal(c,np.load(root/'review55/val.npz')['c'])
labels=(c==gold[:,None]).astype(np.int32)
base=np.vstack([ctx['feats'](j,200)[:,:160] for j in range(0,len(c),100)])
old=ctx['old']
ext=np.dstack([base,old[:,:160],ctx['z'](old)[:,:160]]).astype('float32')
offset=.2*(ctx['a'][:,:160]+np.load(root/'review55/val_mean55.npy'))
print('features',base.shape,ext.shape,flush=True)
# Hold out the entire outer validation fold before choosing negatives in its training portion.
for f,(learn,test) in enumerate(KFold(5,shuffle=True,random_state=42).split(va)):
 dest=Path(f'nested{f}.npz')
 if dest.exists():continue
 y=np.full(c.shape,np.nan)
 for inner,(a,h) in enumerate(KFold(3,shuffle=True,random_state=610+f).split(learn)):
  tr,r=learn[a],learn[h]
  assert not np.intersect1d(np.r_[tr,r],test).size and not np.intersect1d(tr,r).size
  v=[]
  for x in (base,ext):
   model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=42+inner,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=4)
   model.fit(x[tr,:140].reshape(-1,x.shape[2]),labels[tr,:140].ravel(),group=[140]*len(tr))
   v.append(model.booster_.predict(x[r].reshape(-1,x.shape[2]),num_threads=4).reshape(len(r),160))
  y[r]=np.mean(v,0)+offset[r]
 assert np.isfinite(y[learn]).all() and np.isnan(y[test]).all()
 rank=np.take_along_axis(c[learn],np.argsort(-y[learn],axis=1,kind='stable'),1)
 neg=np.stack([row[row!=g][:20] for row,g in zip(rank,gold[learn])])
 np.savez(dest,learn=learn,test=test,neg=neg,rank=rank,s=y[learn])
 print('outer',f,'hit',np.mean((rank[:,:10]==gold[learn,None]).any(1)),flush=True)
