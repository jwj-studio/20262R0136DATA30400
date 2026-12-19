"""Exp56: LambdaRank with per-review aggregation features."""
from pathlib import Path
import sys
d=Path(__file__).resolve().parent;w=d/'review55'
raw=(d/'score52.py').read_text(encoding='utf-8-sig')
exec(compile(raw.split('models={}')[0],'score52','exec'))
part=sys.argv[1]
import pandas as pd,json
tags=['mean55','attention55','mean56','attention56']
extras={k:np.load(w/f'{part}_{k}.npy') for k in tags}
assert np.array_equal(c[:,:160],np.load(w/f'{part}.npz')['c'])
def build(j,mode):
 ext=old[j:j+100]
 parts=[feats(j,200)[:,:160],ext[:,:160],z(ext)[:,:160],a[j:j+100,:160]]
 for k in ([mode] if mode in tags else tags if mode=='both' else []):
  x=extras[k][j:j+100];parts.extend([x,z(x)])
 x=np.dstack(parts).astype(np.float32)
 assert np.isfinite(x).all()
 return x
def path56(k,seed,i):return w/f'lgb_{k}_{seed}_{i}.txt'
seeds=[42,7,123]
if part=='val':
 p=np.load(b/'pool.npz');assert np.array_equal(rows,p['va'])
 labels=(c[:,:160]==p['gold'][rows,None]).astype(np.int32)
 folds=list(KFold(5,shuffle=True,random_state=42).split(rows))
 for key in ['control',*tags,'both']:
  file=w/f'rank_val_{key}.npy'
  if file.exists():continue
  x=np.vstack([build(j,key) for j in range(0,len(c),100)])
  def X(a):return x[a].reshape(-1,x.shape[-1])
  scores=[]
  for seed in seeds:
   s=np.zeros_like(labels,dtype=np.float32)
   for i,(tr,ev) in enumerate(folds):
    model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=seed+i,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=6)
    model.fit(X(tr),labels[tr].ravel(),group=[160]*len(tr))
    s[ev]=model.booster_.predict(X(ev)).reshape(-1,160)
    path56(key,seed,i).write_text(model.booster_.model_to_string(),encoding='utf8')
   scores.append(s)
  np.save(w/f'rank_seeds_{key}.npy',np.stack(scores))
  np.save(file,np.mean(scores,0))
  print(key,np.take_along_axis(labels,idx(np.mean(scores,0))[:,:10],1).sum(),flush=True)
else:
 choice=json.loads((w/'selected.json').read_text())['key']
 if choice and choice.startswith('rank_'):
  key=choice.split('_')[1]
  models=[lgb.Booster(model_str=path56(key,seed,i).read_text(encoding='utf8')) for seed in seeds for i in range(5)]
  scores=[]
  for j in range(0,len(c),100):
   x=build(j,key);flat=x.reshape(-1,x.shape[-1])
   scores.append(np.mean([model.predict(flat,num_threads=5) for model in models],0).reshape(-1,160))
  np.save(w/f'rank_test_{key}.npy',np.vstack(scores))
print('complete')
