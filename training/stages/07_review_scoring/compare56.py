"""Exp56: compare per-review aggregation rankers on validation and test."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json,hashlib
from sklearn.model_selection import KFold
from scipy.stats import binomtest
d=Path(__file__).resolve().parent;w=d/'review55';b=d.parent/'36_bert_electra_only'
part=sys.argv[1]
f=np.load(d/'expand52'/part/'scored.npz');c=f['c'][:,:160];base=f['scores'][:,:160]
assert np.array_equal(c,np.load(w/(part+'.npz'))['c'])
def top(s):return np.take_along_axis(c,(-s).argsort(1,kind='stable')[:,:10],1)
ref=top(base)
if part=='val':
 p=np.load(b/'pool.npz');g=p['gold'][p['va'],None]
 orig=(ref==g).any(1);assert orig.sum()==1520
 folds=list(KFold(5,shuffle=True,random_state=42).split(orig))
 old_rank=np.take_along_axis(c,(-base).argsort(1,kind='stable'),1)==g
 near=old_rank[:,10:20].any(1)
 print('11-20',near.sum())
else:
 sys.path.insert(0,str(d.parents[1]));import utils
 cat,t,test=utils.load_data(d.parents[1]/'data/project_release')
 ids=[v['item_id'] for v in cat]
 old=pd.read_csv(d/'expand52/submission_expand20.csv',dtype=str,keep_default_na=False)
 if not (np.array_equal(old.values[:,1:],np.asarray(ids)[ref])): print('WARNING drift check compare56:23: differs from the original run', flush=True)
 chosen=json.loads((w/'selected.json').read_text())['key']
rows=[]
def evaluate(key,s):
 v=top(s);changed=(np.sort(ref,axis=1)!=np.sort(v,axis=1)).any(1)
 if part=='val':
  hit=(v==g).any(1);delta=hit.astype(int)-orig
  win,loss=sum(delta>0),sum(delta<0)
  rows.append([key,hit.sum(),hit.mean(),win,loss,win-loss,binomtest(win,win+loss).pvalue if win+loss else 1,sum(near&hit),int(changed.sum()),[int(delta[j].sum()) for _,j in folds]])
 else:
  rows.append([key,changed.sum(),changed.mean()])
  if key in (chosen,'mean55_20','mean56_5','attention56_10'):
   file=w/f'submission_{key}.csv'
   utils.write_submission(file,test,v,ids);utils.check_submission(file,test,set(ids))
   df=pd.read_csv(file,dtype=str,keep_default_na=False)
   assert df.shape==old.shape and old.query_id.equals(df.query_id) and np.array_equal(df.values[:,1:],np.asarray(ids)[v])
   print(file,hashlib.sha256(file.read_bytes()).hexdigest())
for key in ['mean55','attention55','mean56','attention56']:
 a=np.load(w/f'{part}_{key}.npy')
 for alpha in [.05,.10,.20]:
  evaluate(f'{key}_{int(alpha*100)}',base+alpha*a)
for key in ['control','mean55','attention55','mean56','attention56','both']:
 path=w/f'rank_{part}_{key}.npy'
 if path.exists():
  s=np.load(path)
  evaluate(f'rank_{key}',s)
  evaluate(f'rank_{key}_mix',(s+base)*.5)
if part=='val':
 tab=pd.DataFrame(rows,columns='method hits R10 gain loss net p near_recovered changed folds'.split())
 best=tab.sort_values(['hits','changed'],ascending=[False,True],kind='stable').iloc[0]
 (w/'selected.json').write_text(json.dumps(dict(key=best.method if best.hits>1520 else None,hits=int(best.hits))))
else:tab=pd.DataFrame(rows,columns='method changed rate'.split())
tab.to_csv(w/(part+'_compare.csv'),index=False)
print(tab.to_string(index=False))


