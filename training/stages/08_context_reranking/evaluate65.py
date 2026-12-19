"""Exp65: evaluate context rescoring and write the submission."""
from compare57 import *
from sklearn.model_selection import KFold
from scipy.special import log_softmax,softmax
from scipy.optimize import minimize
import sys,utils,hashlib,json
def raw_roberta(part,cc):
 result=[]
 for j in range(0,len(cc),100):
  row=[]
  for r,t,k in [(d.parent/'37_roberta',0,100),(d/part,100,140),(d/'expand52'/part,140,160)]:
   off=2000 if part=='test' and not t else 0
   with np.load(r/f'scores/rob{j+off}.npz') as z:
    assert np.array_equal(cc[j:j+100,t:k],z['c'][:,:k-t])
    row.append(np.where(z['flag'][:,:k-t],z['s'][:,:k-t],np.nan))
  result.append(np.hstack(row))
 return np.vstack(result)
def context(part,cc):
 z=np.load(part+'65_inputs.npz')
 v=np.load(part+'65.npy')
 assert np.array_equal(cc[z['ri'],z['ci']],z['ids'])
 a=np.full(cc.shape,np.nan)
 a[z['ri'],z['ci']]=v
 return a
def xmat(rank,base,orig,new):
 h=take(new,rank)
 rob=take(orig,rank)
 assert np.isfinite(h).all()
 prior=take(base,rank)
 return np.stack([prior,h,np.where(np.isfinite(rob),rob,h)],2)
def fit(x,y,mode):
 ok=y.any(1)
 A=x[ok];label=y[ok]
 A=A-A.mean(1,keepdims=True)
 def loss(t):
  z=A@t
  return -(log_softmax(z,axis=1)*label).sum()+25*(t[1:]@t[1:]),np.einsum('ij,ijk->k',softmax(z,axis=1)-label,A)+np.r_[0,50*t[1:]]
 bounds=[(.2,5),(0,0) if mode=='old' else (0,1), (0,0) if mode=='new' else (-1,1)]
 res=minimize(loss,[1.,0.,0.],jac=True,method='L-BFGS-B',bounds=bounds)
 assert res.success
 return res.x
def val():
 old=raw_roberta('val',c);new=context('val',c)
 table={}
 for f,(a,h) in enumerate(KFold(5,shuffle=True,random_state=42).split(va)):
  v=np.load(f'nested{f}.npz')
  assert np.array_equal(v['learn'],a) and np.array_equal(v['test'],h)
  ranks=order(v['s'])[:,5:20]
  x=xmat(ranks,v['s'],old[a],new[a])
  y=take(c[a],ranks)==gold[va[a],None]
  for name in ['joint','new','old']:
   theta=fit(x,y,name)
   print(f,name,len(a),y.sum(),theta.round(4))
   for lo,hi in [(7,13),(5,20)]:
    tag=f'{name}_{lo+1}_{hi}'
    out=table.setdefault(tag,ix.copy())
    test=ix[h,lo:hi]
    out[h,lo:hi]=take(test,order(xmat(test,s[h],old[h],new[h])@theta))
 for tag,j in table.items():
  report(tag,j)
  delta=hit(j).astype(int)-orig
  print(tag,[int(delta[h].sum()) for _,h in KFold(5,shuffle=True,random_state=42).split(va)])
  np.save(tag+'_delta65.npy',delta)
 save('results65')
 j=ix[:,5:20]
 theta=fit(xmat(j,s,old,new),take(c,j)==gold[va,None],'joint')
 print('full',theta)
 np.save('calibration65.npy',theta)
def submit():
 f=np.load(d/'expand52/test/scored.npz')
 cc=f['c'][:,:160];ss=f['scores'][:,:160]+.2*np.load(w/'test_mean55.npy')
 j=order(ss);rank=j[:,5:20]
 ref=take(cc,j[:,:10])
 theta=np.load('calibration65.npy')
 x=xmat(rank,ss,raw_roberta('test',cc),context('test',cc))
 j[:,5:20]=take(rank,order(x@theta))
 v=take(cc,j[:,:10])
 cat,_,test=utils.load_data(d.parents[1]/'data/project_release')
 ids=[v0['item_id'] for v0 in cat]
 old=pd.read_csv(w/'submission_mean55_20.csv',dtype=str,keep_default_na=False)
 if not (np.array_equal(old.values[:,1:],np.asarray(ids)[ref])): print('WARNING drift check evaluate65:80: differs from the original run', flush=True)
 path=Path('submission65.csv')
 utils.write_submission(path,test,v,ids);utils.check_submission(path,test,set(ids))
 df=pd.read_csv(path,dtype=str,keep_default_na=False)
 assert old.query_id.equals(df.query_id) and df.shape==(19858,11) and np.array_equal(df.values[:,1:],np.asarray(ids)[v])
 print('changed',sum((np.sort(ref,1)!=np.sort(v,1)).any(1)),hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':
 if sys.argv[1]=='val':val()
 else:submit()


