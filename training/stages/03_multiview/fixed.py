"""Exp39: fixed-seed LambdaRank baseline over the Exp37 features."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,lightgbm as lgb
from scipy.stats import binomtest
from sklearn.model_selection import KFold
out=Path(sys.argv[1])/'outputs/37_roberta'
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

# exp37
save=Path(__file__).resolve().parent
old=pd.read_csv(out/'ranks.csv')
assert np.array_equal(tab.query_id,old.query_id)
f=np.vstack([features(j,'exp37') for j in range(0,2000,100)])
def read_score(key):
 a=np.load(save/(key+'_fixed.npy'))
 return np.dstack([a,z(a)])
joint=np.dstack([read_score('joint_head'),read_score('joint_soft_head')])
latent=np.dstack([read_score('latent_head'),read_score('latent_only_head')])
xs={'baseline':f,'joint':np.dstack([f,joint]),'latent':np.dstack([f,latent]),'both':np.dstack([f,joint,latent])}
result=[]
for seed in (42,7,123):
 for mode,x in xs.items():
    s=np.zeros_like(labels,dtype=np.float32)
    for i,(tr,ev) in enumerate(folds):
        def X(j):return x[j].reshape(-1,x.shape[-1])
        model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=seed+i,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=6)
        model.fit(X(tr),labels[tr].ravel(),group=[100]*len(tr))
        s[ev]=model.booster_.predict(X(ev)).reshape(-1,100)
    h=rank(s)
    if mode=='baseline':
        if seed==42:assert np.array_equal(h,old.exp37)
        ref=h<=10
    delta=(h<=10).astype(int)-ref;w,l=sum(delta>0),sum(delta<0)
    result.append([seed,mode,sum(h<=10),np.mean(h<=10),w,l,w-l,binomtest(w,w+l).pvalue if w+l else 1,[int(delta[k].sum()) for _,k in folds]])
    print(result[-1],flush=True)
    tab[f'{mode}_{seed}']=h
    pd.DataFrame(result,columns='seed method hits R10 gain loss net p folds'.split()).to_csv(save/'neural_rank.csv',index=False)
tab.to_csv(save/'neural_ranks.csv',index=False)


