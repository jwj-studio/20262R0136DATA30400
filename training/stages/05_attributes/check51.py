"""Exp51 check: reproduce Exp40 out-of-fold rankings before adding attribute features."""
from pathlib import Path
import sys
d=Path(__file__).resolve().parent
sys.argv=['rank40','val','alt']
raw=(d/'rank40.py').read_text(encoding='utf-8-sig')
exec(compile(raw.split(' for key,k,rich in settings:')[0],'rank40','exec'))
import fit51
w=d/'attr51'
x=np.vstack([feats(j,140,True) for j in batches])
arrs=[]
for seed in seeds:
 s=np.zeros_like(labels,dtype=np.float32)
 for i,(tr,ev) in enumerate(folds):
  mod=lgb.Booster(model_str=(models/f'alt_{seed}_{i}.txt').read_text(encoding='utf8'))
  s[ev]=mod.predict(x[ev].reshape(-1,x.shape[-1]),num_threads=5).reshape(-1,140)
 arrs.append(s)
a=np.stack(arrs)
assert np.allclose(a.mean(0),np.load(dest/'alt.npy'),atol=1e-6)
prev=(a+np.load(w/'control_oof.npy'))*.5
s=np.load(w/'val_attr.npy')
results=[]
for seed,base in zip(seeds+['mean'],[*prev,prev.mean(0)]):
 ref=fit51.hit(base,labels)
 for k in ['attr_add','attr','lex','joint','all']:
  if k=='attr_add':new=base+.2*s
  else:
   z1=(a+np.load(w/(k+'_oof.npy')))*.5
   new=z1.mean(0) if seed=='mean' else z1[seeds.index(seed)]
  results.append([seed,int(ref.sum()),*fit51.compare(k,new,labels,ref)])
tab=pd.DataFrame(results,columns='seed ref_hits method hits R10 gain loss net p folds'.split())
tab.to_csv(w/'stability.csv',index=False);print(tab.to_string(index=False))
p=np.load(b/'pool.npz');va=p['va'];g=p['gold'];fit=p['fit']
y=np.unique([v['category_path'] for v in json.loads((d.parents[1]/'data/project_release/train_gold.json').read_bytes())],return_inverse=True)[1]
known=np.full(50000,-1);known[g[fit]]=y[fit]
mask=(known[c]==y[va,None])&labels.any(1)[:,None]
results=[]
for k in ['attr','lex','joint']:
 z1=np.load(w/f'val_{k}.npy')
 diff=(z1[np.arange(len(va)),labels.argmax(1)][:,None]-z1)[mask]
 results.append([k,len(diff),((diff>0)+.5*(diff==0)).mean(),(diff==0).mean()])
pd.DataFrame(results,columns='method n pair tie'.split()).to_csv(w/'same.csv',index=False)
print(results)

