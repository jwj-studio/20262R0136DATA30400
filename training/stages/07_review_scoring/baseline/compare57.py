"""Exp57: compare mean-aggregated review models on validation."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
d=Path(__file__).resolve().parents[1]
b=d.parent/'36_bert_electra_only'
w=d/'review55'
p=np.load(b/'pool.npz')
fit,va,gold=p['fit'],p['va'],p['gold']
assert not np.intersect1d(gold[fit],gold[va]).size
c=np.load(w/'val.npz')['c']
f=np.load(d/'expand52/val/scored.npz')
assert np.array_equal(c,f['c'][:,:160])
base=f['scores'][:,:160]
s=base+.20*np.load(w/'val_mean55.npy')
t=base+.05*np.load(w/'val_mean56.npy')
def order(x):return (-x).argsort(1,kind='stable')
def take(x,i):return np.take_along_axis(x,i,1)
ix=order(s)
band=ix[:,5:20]
def limited(v):
 return np.column_stack([ix[:,:5],take(band,order(v)[:,:5])])
def hit(i):return (take(c,i[:,:10])==gold[va,None]).any(1)
orig=hit(ix)
if not (orig.sum()==1524 and hit(order(t)).sum()==1522): print('WARNING drift check compare57:24: differs from the original run', flush=True)
rows=[]
def report(name,i):
 pred=hit(i)
 z=pred.astype(int)-orig
 a=int(sum(z>0));l=int(sum(z<0))
 change=(np.sort(i[:,:10],1)!=np.sort(ix[:,:10],1)).any(1).sum()
 rows.append([name,pred.sum(),pred.mean(),a,l,change,round(binomtest(a,a+l).pvalue,4) if a+l else 1])
def save(tag):
 df=pd.DataFrame(rows,columns='method hits R10 gain loss changed p'.split())
 df.to_csv(tag+'.csv',index=False)
 print(df.to_string(index=False),flush=True)
if __name__=='__main__':
 gap=take(s,ix[:,9:11]);gap=gap[:,0]-gap[:,1]
 disagree=(np.sort(ix[:,:10],1)!=np.sort(order(t)[:,:10],1)).any(1)
 print('gap threshold',np.median(gap))
 for a in [.25,.5,.75]:
  v=s+a*(t-s)
  report(f'all_{a}',order(v))
  j=limited(take(v,band))
  report(f'band_{a}',j)
  report(f'narrow_{a}',np.where((gap<=np.median(gap))[:,None],j,ix[:,:10]))
  report(f'disagree_{a}',np.where(disagree[:,None],j,ix[:,:10]))
 save('exp57')
