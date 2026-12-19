"""Exp72: calibrate and blend document and train-review evidence over the 28-candidate pool."""
from settings import *
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax,softmax
from sklearn.model_selection import KFold
from scipy.stats import binomtest
import hashlib
u=d/'warm67'
arm=np.load(u/'split67.npz')['arm']
def order(x):return np.argsort(-x,axis=1,kind='stable')
def design(tag):
 f=np.load(tag+'pool.npz')
 c=f['c'];s=f['sv'].astype(float)
 assert np.all(np.diff(s,axis=1)<=1e-6)
 ref=f['rid'][:,5:]
 known=ref>=0
 assert (gold[ref[known]]==c[:,5:][known]).all()
 if tag=='val':assert not np.isin(ref[known],va).any()
 el=np.load(tag+('el.npy' if tag.startswith('proxy') else 'alldoc.npy'))[:,5:].astype(float)
 ro=np.load(tag+'rob.npy')[:,5:].astype(float)
 rv=np.load(tag+'ref.npy')[:,5:].astype(float)
 raw=f['feat'][:,5:].astype(float)
 assert np.isfinite(el).all() and np.isfinite(ro[:,:15]).all() and np.all(np.isfinite(ro).sum(1)==18)
 assert np.array_equal(np.isfinite(rv),known)
 # Source ranks 6 to 20 stay in order when there is no review adjustment.
 spread=np.maximum(s[:,0]-s[:,-1],.15)[:,None]
 prior=.5*(s-s[:,4:5])/spread+.5*np.log(10/np.arange(6,21))[None,:]
 anchor=np.pad(prior,((0,0),(0,8)))
 new=np.broadcast_to(np.arange(23)>=15,anchor.shape)
 def doc(v):
  center=np.median(v[:,:15],axis=1,keepdims=True)
  return np.where(new,np.clip((v-center)/v[:,:15].std(1,keepdims=True).clip(.65),-3,3),0.)
 parts=[anchor,new,doc(el),np.nan_to_num(doc(ro),nan=-1.),new&~np.isfinite(ro)]
 ends=[len(parts)]
 parts.append(known)
 def support(a):
  cnt=known.sum(1,keepdims=True)
  y=np.where(known,a,0)
  centered=np.where(known,y-y.sum(1,keepdims=True)/cnt,0)
  unit=np.sqrt((centered**2).sum(1,keepdims=True)/cnt).clip(1e-6)
  score=np.clip(centered/unit,-3,3)
  parts.extend([score, np.maximum(score-1,0)])
 support(np.log1p(raw[:,:,0]));support(raw[:,:,1])
 ends.append(len(parts))
 support(rv)
 ends.append(len(parts))
 x=np.stack(parts,2)
 assert np.isfinite(x).all() and (known.sum(1)>=6).all()
 return c,x,ends
def predict(c,x,theta,scale=1.):
 scores=x[:,:,:len(theta)]@theta
 if scale!=1:
  base=x[:,:,:5]@theta[:5]
  scores=base+scale*(scores-base)
 idx=order(scores)[:,:5]
 return np.column_stack([c[:,:5],take(c[:,5:],idx)])
def fit_model(a,y,w,k):
 # Conditional likelihood on the queries with a positive in this reranking window.
 eligible=y.any(1);a=a[eligible,:,:k];w=w[eligible];y=y[eligible]
 def obj(t):
  s=a@t
  reg=np.full(k,16.);reg[0:2]=2
  return -(log_softmax(s,axis=1)*y*w[:,None]).sum()+.5*np.dot(reg,t*t),np.einsum('ijk,ij->k',a,(softmax(s,axis=1)-y)*w[:,None])+reg*t
 bounds=[(.3,6),(-6,0),(0,3),(0,3),(-3,1)]+([(None,None)]+[(0,2)]*(k-6) if k>5 else [])
 r=minimize(obj,np.zeros(k),method='L-BFGS-B',jac=True,bounds=bounds)
 assert r.success,r.message
 return r.x
def measure(label,name,old,new,truth):
 prev=(old==truth[:,None]).any(1);after=(new==truth[:,None]).any(1)
 delta=after.astype(int)-prev;g=sum(delta>0);l=sum(delta<0)
 return [label,name,prev.sum(),after.sum(),after.mean(),g,l,round(binomtest(g,g+l).pvalue,5) if g+l else 1,(np.sort(old,1)!=np.sort(new,1)).any(1).sum()]
def evaluate():
 features=[design('proxy'+str(i)) for i in range(2)]
 pc=np.stack([v[0] for v in features]);px=np.stack([v[1] for v in features])
 vc,vx,ends=design('val')
 truth=gold[va]
 assert np.array_equal(pc[0,:,:20],pc[1,:,:20])
 if not ((vc[:,:10]==truth[:,None]).any(1).sum()==1529): print('WARNING drift check blend72:78: differs from the original run', flush=True)
 # Use a 40% training scenario, not an estimate of the true hidden warm rate.
 w=np.stack([np.where(arm==i,.8,1.2) for i in range(2)])
 result=[];coefs={};saved={}
 for name,k in zip('ABC',ends):
  def train_fold(a):
   return fit_model(px[:,a].reshape(-1,23,px.shape[3]),(pc[:,a,5:]==truth[a,None]).reshape(-1,23),w[:,a].ravel(),k)
  out=np.zeros_like(pc[:,:,:10]);actual=np.zeros_like(vc[:,:10])
  for a,h in KFold(5,shuffle=True,random_state=71).split(va):
   theta=train_fold(a)
   for i in [0,1]:out[i,h]=predict(pc[i,h],px[i,h],theta)
   actual[h]=predict(vc[h],vx[h],theta)
  coefs[name]=train_fold(np.arange(len(va)))
  print(name,coefs[name].round(3))
  saved[name]=out;saved[name+'val']=actual
  for mode,ii in [('warm',arm),('cold',1-arm)]:
   result.append(measure(mode,name,pc[0,:,:10],out[ii,np.arange(len(va))],truth))
  result.append(measure('5review_cold',name,vc[:,:10],actual,truth))
 tab=pd.DataFrame(result,columns='scenario method before hits R10 gain loss p changed'.split())
 print(tab.to_string(index=False));tab.to_csv('results72.csv',index=False)
 np.savez('calibration72.npz',**coefs);np.savez('validation72.npz',**saved)
def submit():
 c,x,ends=design('test')
 coefs=np.load('calibration72.npz')
 cat,_,test=utils.load_data(root/'data/project_release')
 ids=np.array([a['item_id'] for a in cat])
 base=pd.read_csv(d/'mining61/submission65.csv',dtype=str,keep_default_na=False)
 assert np.array_equal(base.values[:,1:],ids[c[:,:10]]) and len(c)==19858
 out=[]
 for name in 'ABC':
  pred=predict(c,x,coefs[name])
  path=Path(f'submission72{name}.csv')
  utils.write_submission(path,test,pred,ids.tolist());utils.check_submission(path,test,set(ids))
  df=pd.read_csv(path,dtype=str,keep_default_na=False)
  assert df.shape==(19858,11) and df.query_id.equals(base.query_id) and df.columns.equals(base.columns)
  if not (np.array_equal(df.values[:,1:],ids[pred]) and (pred[:,:5]==c[:,:5]).all()): print('WARNING drift check blend72:113: differs from the original run', flush=True)
  changed=(np.sort(pred,1)!=np.sort(c[:,:10],1)).any(1)
  extra=(pred[:,:,None]==c[:,None,20:]).any(2)
  if name=='A':assert np.array_equal(extra.any(1),changed)
  out.append([name,changed.sum(),extra.any(1).sum(),extra.sum(),hashlib.sha256(path.read_bytes()).hexdigest()])
 df=pd.DataFrame(out,columns='method changed extra_queries extra_items sha256'.split())
 df.to_csv('files72.csv',index=False);print(df.to_string(index=False))
if __name__=='__main__':
 if sys.argv[1]=='val':evaluate()
 else:submit()
