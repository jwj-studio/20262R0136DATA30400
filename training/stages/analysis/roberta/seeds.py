"""Analysis only (not on the final path): seed stability of the Exp37 ranker, written to seeds.csv."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,lightgbm as lgb
from scipy.stats import binomtest
from sklearn.model_selection import KFold
out=Path(__file__).resolve().parent
root=out.parents[1]
src=out.parent/'36_bert_electra_only'
sys.path.insert(0,str(root))
import utils
cat,t,test=utils.load_data(root/'data/project_release')
ids=[z['item_id'] for z in cat]
p=np.load(src/'pool.npz')
va=p['va']
gold=p['gold'][va]
assert np.array_equal(va,utils.make_splits(len(t),n_val=2000,seed=42)['val'])
assert [ids[g] for g in gold]==[t[i]['item_id'] for i in va]
full='test' in sys.argv
data=np.load(src/'features.npz')
rows=data['rows'];c=data['c'];rare=data['rare'];ret=data['ret'];attr=data['attr']
assert np.array_equal(rows,np.r_[va,np.arange(len(t),len(t)+len(test))])
assert np.array_equal(c,p['c'][rows,:100])
labels=(c[:2000]==gold[:,None]).astype(np.int32)
folds=list(KFold(5,shuffle=True,random_state=42).split(va))
def z(x):return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1e-6)
def idx(x):return (-x).argsort(1,kind='stable')
def ce(x):
    gap=x-x.max(1,keepdims=True);prob=np.exp(gap)
    return [x,z(x),prob/prob.sum(1,keepdims=True),gap,1/(11+idx(x).argsort(1))]
def read(tag,j):
    with np.load(src/f'scores/{tag}{j}.npz') as f:
        assert np.array_equal(f['c'],c[j:j+100])
        return f['y']
def features(j,mode):
    e=read('electra',j)
    b,flag=read('bert',j).transpose(2,0,1)

    with np.load(out/f'scores/rob{j}.npz') as u:
        assert np.array_equal(u['c'],c[j:j+100]) and np.array_equal(u['flag'],flag)
        rob=u['s']
    e0=e[:,:,0];peak=e[:,:,:3].max(2)
    x=ret[j:j+100];a=attr[j:j+100];r=rare[j:j+100]
    main=b if mode=='control' else rob
    parts=[*ce(main),flag,*ce(e0),(z(main)+z(e0))/2,np.minimum(z(main),z(e0)),x,z(x[:,:,2]),z(x[:,:,5]),a,peak,z(peak),peak-e0,e[:,:,3:].max(2),r]
    if mode=='exp38':parts.extend([*ce(b),(z(b)+z(e0))/2,np.minimum(z(b),z(e0))])
    f=np.dstack(parts).astype(np.float32)
    assert np.isfinite(f).all()
    return f
def rank(s):
    y=np.take_along_axis(labels,idx(s),1)
    return np.where(y.any(1),y.argmax(1)+1,101)
tab=pd.DataFrame(dict(query_id=[t[i]['query_id'] for i in va],category=[t[i]['category_path'].split('>')[0].strip() for i in va]))
def path(mode,i):return out/f'lt_{mode}_{i}.txt'
def fit(mode):
    f=np.vstack([features(j,mode) for j in range(0,2000,100)])
    s=np.zeros_like(labels,dtype=np.float32)
    for i,(tr,ev) in enumerate(folds):
        def X(j):return f[j].reshape(-1,f.shape[-1])
        model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=seed+i,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=6)
        model.fit(X(tr),labels[tr].ravel(),group=[100]*len(tr))
        s[ev]=model.booster_.predict(X(ev)).reshape(-1,100)
    return rank(s)


scores=[]
for seed in (42,7,123,2026,314):
    h=[fit(mode)<=10 for mode in ['control','exp37','exp38']]
    a,b,c1=h
    scores.append([seed,*[int(sum(i)) for i in h],int(sum(b)-sum(a)),int(sum(c1)-sum(a)),int(sum(c1)-sum(b))])
    print(scores[-1],flush=True)
pd.DataFrame(scores,columns='seed control exp37 exp38 exp37_net exp38_net exp38_vs_37'.split()).to_csv(out/'seeds.csv',index=False)
