"""Exp51: ranking with attribute features."""
from pathlib import Path
import sys
d=Path(__file__).resolve().parent;w=d/'attr51'
part=sys.argv[1]
sys.argv=['rank40',part,'alt']
raw=(d/'rank40.py').read_text(encoding='utf-8-sig')
exec(compile(raw.split(' for key,k,rich in settings:')[0],'rank40','exec'))
import fit51
alt_score,prev=fit51.baseline(part)
z43=d/'category43'
old=np.load(z43/'exp43.npz')['features'] if part=='val' else np.load(z43/'exp43_test.npy')
if part=='val':
 assert np.array_equal(c,np.load(z43/'exp43.npz')['c'])
 if not (fit51.hit(prev,labels).sum()==1517): print('WARNING drift check rank51:14: differs from the original run', flush=True)
A,L,J=[np.load(w/f'{part}_{k}.npy') for k in ['attr','lex','joint']]
def features(j,key):
 a=old[j:j+100];fs=[feats(j,140,True),a,z(a)]
 for f in {'control':[],'attr':[A],'lex':[L],'joint':[J],'all':[A,L,J]}[key]:
  y=f[j:j+100];fs.extend([y,z(y)])
 x=np.dstack(fs).astype(np.float32);assert np.isfinite(x).all()
 return x
def path51(key,i,seed):return w/f'{key}_{i}_{seed}.txt'
if part=='val':
 result=[]
 for key in ['control','attr','lex','joint','all']:
  x=np.vstack([features(j,key) for j in batches])
  def X(i):return x[i].reshape(-1,x.shape[-1])
  scores=[]
  for seed in seeds:
   s=np.zeros_like(labels,dtype=np.float32)
   for i,(tr,ev) in enumerate(folds):
    model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=seed+i,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=6)
    model.fit(X(tr),labels[tr].ravel(),group=[140]*len(tr))
    s[ev]=model.booster_.predict(X(ev)).reshape(-1,140)
    path51(key,i,seed).write_text(model.booster_.model_to_string(),encoding='utf8')
   scores.append(s)
  if key=='control':assert np.allclose(scores,np.load(z43/'exp43_oof.npy'),atol=1e-6)
  np.save(w/(key+'_oof.npy'),scores)
  s=np.mean(scores,0)
  for name,arr in [(key,s),(key+'_mix',(s+alt_score)/2)]:
   a=fit51.compare(name,arr,labels,fit51.hit(prev,labels))
   result.append(a);print(a,flush=True)
  pd.DataFrame(result,columns='method hits R10 gain loss net p folds'.split()).to_csv(w/'rank.csv',index=False)
else:
 assert part=='test' and np.array_equal(rows,np.arange(20000,39858))
 catalog,train,test=utils.load_data(d.parents[1]/'data/project_release')
 ids=[v['item_id'] for v in catalog]
 def submit(name,arr):
  assert arr.shape==c.shape and np.isfinite(arr).all()
  top=np.take_along_axis(c,idx(arr)[:,:10],1)
  f=w/f'submission_51_{name}.csv'
  utils.write_submission(f,test,top,ids)
  utils.check_submission(f,test,set(ids))
  t=pd.read_csv(f,dtype=str,keep_default_na=False)
  assert np.array_equal(t.to_numpy()[:,1:],np.array(ids)[top]) and t.query_id.tolist()==[q['query_id'] for q in test]
  print(name,len(t),hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
 submit('attr_add',prev+.2*A)
 frame=pd.read_csv(w/'rank.csv')
 best=frame.loc[frame.hits.idxmax()]
 if best.hits>1517:
  key=best.method.split('_')[0]
  ms=[lgb.Booster(model_str=path51(key,i,seed).read_text(encoding='utf8')) for seed in seeds for i in range(5)]
  scores=[]
  for j in batches:
   x=features(j,key)
   scores.append(np.mean([mod.predict(x.reshape(-1,x.shape[-1]),num_threads=6) for mod in ms],0).reshape(-1,140))
  s=np.vstack(scores)
  submit(best.method,(s+alt_score)/2 if best.method.endswith('_mix') else s)
print('complete')

