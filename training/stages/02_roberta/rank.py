"""Exp37 ranking: five-fold LambdaRank with added RoBERTa scores."""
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
        model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=42+i,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=6)
        model.fit(X(tr),labels[tr].ravel(),group=[100]*len(tr))
        path(mode,i).write_text(model.booster_.model_to_string(),encoding='utf8')
        s[ev]=model.booster_.predict(X(ev)).reshape(-1,100)
    np.save(out/f'val_{mode}.npy',s)
    return rank(s)

if not full:
    ref=pd.read_csv(src/'ranks.csv')
    assert np.array_equal(ref.query_id,tab.query_id)
    b=np.vstack([read('bert',j)[:,:,0] for j in range(0,2000,100)])
    rob=np.vstack([np.load(out/f'scores/rob{j}.npz')['s'] for j in range(0,2000,100)])
    tab['bert50']=rank(b)
    tab['rob50']=rank(rob)
    for m in ['control','exp37','exp38']:
        tab[m]=fit(m)
    assert np.array_equal(tab.control,ref['max'])
    tab.to_csv(out/'ranks.csv',index=False)
    result=[]
    for key,baseline in [('bert50','bert50'),('rob50','bert50'),('control','control'),('exp37','control'),('exp38','control'),('exp38','exp37')]:
        x=tab[key].to_numpy()
        delta=(x<=10).astype(int)-(tab[baseline].to_numpy()<=10)
        w,l=int(sum(delta>0)),int(sum(delta<0))
        boot=np.random.default_rng(42).multinomial(len(x),[w/len(x),l/len(x),1-(w+l)/len(x)],50000)
        lo,hi=np.quantile((boot[:,0]-boot[:,1])/len(x),[.025,.975])
        result.append([key,int(sum(x<=10)),np.mean(x<=1),np.mean(x<=10),baseline,w,l,w-l,lo,hi,binomtest(w,w+l).pvalue if w+l else 1,[int(delta[k].sum()) for _,k in folds]])
    frame=pd.DataFrame(result,columns='model hits R1 R10 ref gained lost net low high p folds'.split())
    frame.to_csv(out/'comparison.csv',index=False)
    print(frame.to_string(index=False))
    z=tab[['control','exp37','exp38']].le(10).groupby(tab.category).sum()
    z['n']=tab.groupby('category').size()
    z.sort_values('n',ascending=False).to_csv(out/'categories.csv')
else:
    assert len(test)==19858
    for mode in ['exp37','exp38']:
        models=[lgb.Booster(model_str=path(mode,i).read_text(encoding='utf8')) for i in range(5)]
        scores=[]
        for j in range(2000,len(c),100):
            f=features(j,mode)
            x=f.reshape(-1,f.shape[2])
            y=np.mean([m.predict(x,num_threads=5) for m in models],0).reshape(-1,100)
            scores.append(y)
        s=np.vstack(scores)
        assert s.shape==c[2000:].shape and np.isfinite(s).all()
        np.save(out/f'test_{mode}.npy',s)
        top=np.take_along_axis(c[2000:],idx(s)[:,:10],1)
        file=out/f'submission_{mode}.csv'
        utils.write_submission(file,test,top,ids)
        utils.check_submission(file,test,set(ids))
        print(mode,len(top),hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)


