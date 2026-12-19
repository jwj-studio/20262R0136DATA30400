"""Exp83: align temporal features with ranker inputs and evaluate."""
from timed import *
import timed
def aligned(t):
 c,x,s=default(t)
 a=np.load(t+('time.npy' if t.startswith('proxy') else 'subtime.npy'))
 mask=(a[:,:,4]>0)[:,:,None]
 center=np.array([5.66,6.46,4.43,1.07,6.09,6.48,7.16,.30])
 std=np.array([2,1.5,3,1,.8,1.5,1,.5])
 return c,np.dstack([x,np.where(mask,(a-center)/std,0)]).astype('f'),s
def variations(f):
 c,s,lin,tr=[f[k] for k in ['c','s','lin','tree']]
 def fixed(v):return np.column_stack([c[:,:5],take(c[:,5:],e.order(v)[:,:5])])
 def center(v):
  v=v[:,5:];return v-np.sort(v[:,:23],axis=1)[:,[-5]]
 yield '77B',fixed(s)
 joint=.6*center(lin)+.55*center(tr)
 prior=s-np.sort(s,axis=1)[:,[-5]]
 known=f['known'][:,5:]
 for alpha in [.5,.75,1.]:
  for penalty in [0,.35,.7]:
   v=joint.copy();v[:,:23]=alpha*v[:,:23]+(1-alpha)*prior
   v[:,23:]-=(1-alpha)*.45
   v-=known*penalty
   name=f'a{alpha}p{penalty}'
   yield name,fixed(v)
   if penalty==.35:
    yield name+'28',fixed(v[:,:23])
    free=tr.copy();free[:,5:]=v+np.sort(tr[:,5:28],axis=1)[:,[-5]]
    free[:,:5]-=penalty*f['known'][:,:5]
    yield name+'free',take(c,e.order(free)[:,:10])
def get(t):
 f=dict(np.load('aligned/'+t+'83.npz'));f['known']=np.load(t+'short.npz')['rid']>=0
 return f
def run(test):
 orig.design=aligned
 h=Path.cwd();Path('aligned').mkdir(exist_ok=True)
 def fromhome(t):
  os.chdir(h)
  try:return aligned(t)
  finally:os.chdir(h/'aligned')
 orig.design=fromhome;os.chdir('aligned')
 orig.train(test)
 os.chdir(h)
 if test:return
 pred=[dict(variations(get(t))) for t in tags[:3]]
 rows=[]
 for mode,idx in [('warm',arm),('cold',1-arm),('cold5',None)]:
  for key in pred[0]:
   p=pred[2][key] if idx is None else np.stack([j[key] for j in pred[:2]])[idx,ii]
   if key=='77B':
    old=p;assert np.array_equal(old,np.load(l/'oof77.npz')['77B'+mode])
   delta=hit(p).astype(int)-hit(old)
   rows.append([*e.measure(mode,key,old,p,gold[va]),[int(delta[h].sum()) for _,h in folds]])
 df=pd.DataFrame(rows,columns='mode name prev hits recall gain loss p changed folds'.split())
 df.to_csv('aligned/results83.csv',index=False)
 print(df.pivot(index='name',columns='mode',values='hits').to_string())
if __name__=='__main__':run('test' in sys.argv)
