"""Exp83: collect review timestamps for the 40-candidate shortlist."""
from prior import *
def dates():
 cat,t,test=utils.load_data(root/'data/project_release')
 def days(t):return np.array([[v['timestamp'] for v in q['reviews']] for q in t])/86400000
 a=days(t);b=days(test)
 z=np.load(d/'warm67/split67.npz')
 split=take(a,z['o'])
 for tag in tags:
  f=np.load(tag+'short.npz');rid=f['rid'];known=rid>=0
  if tag.startswith('proxy'):q=split[va,:3];r=split[:,3:]
  else:q=b if tag=='test' else a[va];r=a
  def stats(v):
   return np.median(v,axis=-1),v.mean(-1),v.std(-1),v.min(-1),v.max(-1)
  med,avg,sd,lo,hi=stats(q[:,None])
  m,a0,s,l,h=stats(r[rid])
  near=np.minimum.reduce([abs(r[rid,j]-q[:,None,k]) for j in range(r.shape[1]) for k in range(q.shape[1])])
  dist=abs(avg-a0)
  gap=np.maximum(lo-h,l-hi)
  spread=90+sd+s
  x=np.stack([np.log1p(near),np.log1p(dist),np.log1p(np.maximum(gap,0)),np.log1p(dist/spread),np.log(spread),np.log1p(abs(m-med)),np.log(30+np.maximum(hi,h)-np.minimum(lo,l)),gap<0],2)
  np.save(tag+'time.npy',np.where(known[:,:,None],x,0).astype('f'))
  best=f['x'][:,:,12].argmax(1);strong=np.where((best==0)&known[:,0])[0]
  print(tag,'strong',len(strong))
  for mask in [(np.arange(40)==0)&(best[:,None]==0),known&(np.arange(40)>=28)]:
   print(np.percentile(gap[mask],[10,50,90]).round(),np.percentile(dist[mask],[10,50,90]).round(),(gap[mask]<0).mean())
if __name__=='__main__':dates()
