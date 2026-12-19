"""Exp83: add normalized temporal features to the ranker design matrix."""
from rank83 import *
import rank83 as orig
default=orig.design
def timed(t):
 c,x,s=default(t)
 a=np.load(t+'time.npy')
 mask=(a[:,:,4]>0)[:,:,None]
 center=np.array([5.66,6.46,4.43,1.07,6.09,6.48,7.16,.30])
 std=np.array([2,1.5,3,1,.8,1.5,1,.5])
 v=np.where(mask,(a-center)/std,0)
 return c,np.dstack([x,v]).astype('f'),s
def preds(f):
 c,s,lin,tr=[f[k] for k in ['c','s','lin','tree']]
 def fixed(v):return np.column_stack([c[:,:5],take(c[:,5:],e.order(v)[:,:5])])
 def center(v):
  v=v[:,5:];return v-np.sort(v[:,:23],axis=1)[:,[-5]]
 yield '77B',fixed(s)
 yield 'dateLinear',fixed(lin[:,5:])
 yield 'dateTree',fixed(tr[:,5:])
 yield 'dateFree',take(c,e.order(tr)[:,:10])
 joint=.6*center(lin)+.55*center(tr)
 prior=s-np.sort(s,axis=1)[:,[-5]]
 for name,alpha in [('dateSafe',.35),('dateMix',.7),('dateFull',1.)]:
  v=joint.copy();v[:,:23]=alpha*v[:,:23]+(1-alpha)*prior
  v[:,23:]-=(1-alpha)*.45
  yield name,fixed(v)
  yield name+'28',fixed(v[:,:23])
if __name__=='__main__':
 orig.design=timed;orig.predictions=preds
 test='test' in sys.argv
 # Redirect outputs to separate directory for this variant
 home0=Path.cwd()
 def fromhome(t):
  os.chdir(home0)
  try:return timed(t)
  finally:os.chdir(home0/'date')
 orig.design=fromhome
 Path('date').mkdir(exist_ok=True);os.chdir('date')
 orig.train(test)
 if not test:orig.evaluate()
