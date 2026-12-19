"""Exp83: temporal features from three-versus-two review resampling."""
from prior import *
from itertools import combinations
def temporal(q,r):
 def stats(v):return np.median(v,axis=-1),v.mean(-1),v.std(-1),v.min(-1),v.max(-1)
 med,avg,sd,lo,hi=stats(q)
 m,a,s,l,h=stats(r)
 near=np.minimum.reduce([abs(r[:,j]-q[:,k]) for j in range(r.shape[1]) for k in range(q.shape[1])])
 dist=abs(avg-a);gap=np.maximum(lo-h,l-hi);spread=90+sd+s
 return np.stack([np.log1p(near),np.log1p(dist),np.log1p(np.maximum(gap,0)),np.log1p(dist/spread),np.log(spread),np.log1p(abs(m-med)),np.log(30+np.maximum(hi,h)-np.minimum(lo,l)),gap<0],1)
def run():
 _,train,test=utils.load_data(root/'data/project_release')
 def days(t):return np.array([[v['timestamp'] for v in q['reviews']] for q in t])/86400000
 a=days(train);b=days(test)
 for tag in ['val','test']:
  rid=np.load(tag+'short.npz')['rid']
  q=b if tag=='test' else a[va];i,j=np.where(rid>=0)
  out=np.zeros((*rid.shape,8),'f')
  combos=list(combinations(range(5),3));pairs=list(combinations(range(5),2))
  for st in range(0,len(i),40000):
   h=i[st:st+40000];k=j[st:st+40000]
   x=q[h];y=a[rid[h,k]]
   T=0
   for m,c in enumerate(combos):
    for offset in [0,3,7]:
     T+=temporal(x[:,c],y[:,pairs[(m+offset)%10]])
   out[h,k]=T/30
   print(tag,st,len(i))
  np.save(tag+'subtime.npy',out)
if __name__=='__main__':run()
