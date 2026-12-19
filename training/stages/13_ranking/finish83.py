"""Exp83A: final ranker combination and submission."""
from aligned83 import *
import hashlib
from scipy.stats import binomtest
choices={'83A':'a1.0p0.35free','83B':'a0.5p0.35free','83M':'a0.75p0.35free'}
def generate(t):
 f=dict(np.load('extra/'+t+'83.npz'));short=np.load(t+'short.npz');c=short['c']
 assert np.array_equal(f['c'],c)
 assert np.isfinite(f['tree']).all() and np.isfinite(f['lin']).all()
 f['known']=short['rid']>=0
 rid=short['rid'];k=f['known']
 assert (gold[rid[k]]==c[k]).all()
 if t=='val':assert not np.isin(rid[k],va).any()
 if t.startswith('proxy'):
  z=np.load(d/'warm67/split67.npz');assert z['mask'][int(t[-1]),rid[k]].all()
  assert not z['collisions'][va].any()
 assert (np.diff(np.sort(c,axis=1),axis=1)>0).all()
 p=dict(variations(f))
 return {name:p[key] for name,key in dict({'77B':'77B'},**choices).items()}
def check():
 ps=[generate(t) for t in tags[:3]]
 metrics=[];saved={}
 for mode,idx in [('warm',arm),('cold',1-arm),('cold5',None)]:
  for name in ps[0]:
   p=ps[2][name] if idx is None else np.stack([v[name] for v in ps[:2]])[idx,ii]
   saved[mode+name]=p
   if name=='77B':
    old=p;assert np.array_equal(old,np.load(l/'oof77.npz')['77B'+mode])
   delta=hit(p).astype(int)-hit(old)
   prev=hit(old).sum();gain=(delta>0).sum();loss=(delta<0).sum()
   score=hit(p).sum()
   metrics.append([mode,name,prev,score,score/len(p),gain,loss,binomtest(gain,gain+loss).pvalue if gain+loss else 1,[int(delta[h].sum()) for _,h in folds]])
 np.savez('predictions83.npz',**saved)
 df=pd.DataFrame(metrics,columns='mode name prev hits recall gains losses paired_p folds'.split())
 df.to_csv('summary83.csv',index=False);print(df.to_string(index=False))
def submit():
 cat,t,test=utils.load_data(root/'data/project_release')
 ids=np.array([a['item_id'] for a in cat])
 oldfile=l/'submission77B.csv'
 if not (hashlib.sha256(oldfile.read_bytes()).hexdigest()=='cfd53876df9d1f901a8a779658c7c9c2ca1696a9331aaa5d407eb07d458283db'): print('WARNING drift check finish83:39: differs from the original run', flush=True)
 read=lambda p:pd.read_csv(p,dtype=str,keep_default_na=False)
 old=read(oldfile);pred=generate('test')
 if not (np.array_equal(ids[pred['77B']],old.values[:,1:])): print('WARNING drift check finish83:42: differs from the original run', flush=True)
 rows=[]
 for name in ['83A','83B','83M']:
  p=pred[name];dest=Path('submission'+name+'.csv')
  assert (np.diff(np.sort(p,axis=1),axis=1)>0).all()
  utils.write_submission(dest,test,p,ids.tolist())
  utils.check_submission(dest,test,set(ids))
  new=read(dest)
  assert new.shape==(19858,11) and old.columns.equals(new.columns)
  assert np.array_equal(new.values[:,0],old.values[:,0]) and new.iloc[:,0].is_unique
  assert np.array_equal(ids[p],new.values[:,1:])
  def delta(q):return (np.sort(p,axis=1)!=np.sort(q,axis=1)).any(1).sum()
  rows.append([name,delta(pred['77B']),delta(pred['83A']),np.isin(p,gold).mean(),hashlib.sha256(dest.read_bytes()).hexdigest()])
 frame=pd.DataFrame(rows,columns=['name','changed_vs_77B','changed_vs_83A','known_share','sha256'])
 frame.to_csv('files83.csv',index=False);print(frame.to_string(index=False))
if __name__=='__main__':
 check()
 if 'submit' in sys.argv:submit()
