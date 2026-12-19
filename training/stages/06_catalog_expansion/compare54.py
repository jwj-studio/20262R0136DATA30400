"""Exp54: compare candidate-pool sizes and rankers on validation; write the chosen submission."""
from pathlib import Path
import numpy as np,sys,pandas as pd,json,hashlib
from scipy.stats import binomtest
from sklearn.model_selection import KFold
d=Path(__file__).resolve().parent
w=d/'expand52';part=sys.argv[1];dest=w/part
sys.path.insert(0,str(d.parents[1]))
import utils
v=np.load(dest/'scored.npz')
s,c,m,a=[v[x] for x in ('scores','c','components','attr')]
x=np.load(dest/'new.npz')
rows=x['rows']
assert np.array_equal(x['c'],c) and np.array_equal(np.load(d/part/'new.npz')['c'],c[:,:140])
def order(z):return (-z).argsort(1,kind='stable')
def at(z,i):return np.take_along_axis(z,i,axis=1)
top=order(s[:,:140])[:,:10]
base=at(c,top)
old=at(s,top)
if part=='val':
 p=np.load(d.parent/'36_bert_electra_only/pool.npz');assert np.array_equal(rows,p['va'])
 g=p['gold'][rows,None]
 prev=(base==g).any(1);assert prev.sum()==1518
 assert np.array_equal(prev,pd.read_csv(d/'attr51/ranks.csv').after.values<=10)
 folds=list(KFold(5,shuffle=True,random_state=42).split(rows))
 tab=pd.DataFrame({'row':rows,'before':prev})
else:
 assert part=='test' and np.array_equal(rows,np.arange(20000,39858))
 catalog,train,test=utils.load_data(d.parents[1]/'data/project_release')
 ids=[u['item_id'] for u in catalog]
 orig=pd.read_csv(d/'attr51/submission_51_attr_add.csv',dtype=str,keep_default_na=False)
 assert np.array_equal(orig.to_numpy()[:,1:],np.asarray(ids)[base])
 chosen=json.loads((w/'recommend.json').read_text())['best']
threshold=w/'threshold.json'
if part=='val':
 threshold.write_text(json.dumps({'tenth':float(np.median(old[:,9])),'gap':float(np.median(old[:,9]-at(s,order(s[:,:140])[:,10:11])[:,0]))}))
th=json.loads(threshold.read_text())
weak=old[:,9]<th['tenth']
gap=old[:,9]-at(s,order(s[:,:140])[:,10:11])[:,0]
close=gap<=th['gap']
conditions=[]
for j in range(2):
 z=m[:,:,j]+.2*a
 bar=at(z,order(z[:,:140])[:,9:10])
 conditions.append(z[:,140:]>bar)
agreed=conditions[0]&conditions[1]
has_attr=a[:,140:]>0
gate=weak[:,None] | agreed
records=[]
def evaluate(name,k,extra):
 sc=np.hstack([s[:,:140],extra[:,:k]])
 rank=order(sc)[:,:10]
 topnew=at(c,rank)
 changed=(np.sort(base,axis=1)!=np.sort(topnew,axis=1)).any(1)
 assert np.array_equal(changed,(rank>=140).any(1))
 if part=='val':
  hit=(topnew==g).any(1);diff=hit.astype(int)-prev
  gain,loss=int(sum(diff>0)),int(sum(diff<0))
  assert not (hit&~prev&(c[:,:140]==g).any(1)).any()
  records.append([name,k+140,int((c[:,:140+k]==g).any(1).sum()),int(hit.sum()),hit.mean(),gain,loss,gain-loss,binomtest(gain,gain+loss).pvalue if gain+loss else 1,int(changed.sum()),changed.mean(),[int(diff[j].sum()) for _,j in folds]])
  tab[name]=diff
 else:
  records.append([name,k+140,int(changed.sum()),changed.mean(),int((rank>=140).sum())])
  if name==chosen:
   file=w/f'submission_{chosen}.csv'
   utils.write_submission(file,test,topnew,ids);utils.check_submission(file,test,set(ids))
   frame=pd.read_csv(file,dtype=str,keep_default_na=False)
   assert frame.shape==(19858,11) and frame.query_id.tolist()==orig.query_id.tolist() and np.array_equal(frame.to_numpy()[:,1:],np.asarray(ids)[topnew])
   print(file,len(frame),hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)
new=s[:,140:]
for k in [20,40,60]:
 evaluate('expand'+str(k),k,new)
for name,flag in [('agreement',agreed),('weak',weak[:,None]),('boundary',close[:,None]),('conditional',gate),('attribute',has_attr|agreed)]:
 evaluate(name,60,np.where(flag,new,-np.inf))
# Downweight disagreement by taking the lower of the two marginal scores.
margins=[]
for j in range(2):
 z=m[:,:,j]+.2*a
 margins.append(z[:,140:]-at(z,order(z[:,:140])[:,9:10]))
evaluate('conservative',60,old[:,9,None]+np.minimum(*margins))
if part=='val':
 df=pd.DataFrame(records,columns='method K reachable hits R10 gain loss net p changed rate folds'.split())
 df.to_csv(w/'validation.csv',index=False);tab.to_csv(w/'deltas.csv',index=False)
 best=df.sort_values(['hits','K','changed'],ascending=[False,True,True],kind='stable').iloc[0]
 (w/'recommend.json').write_text(json.dumps({'best':best.method,'hits':int(best.hits),'improved':bool(best.hits>1518)}))
else:
 df=pd.DataFrame(records,columns='method K changed rate inserted'.split())
 df.to_csv(w/'test_changes.csv',index=False)
print(df.to_string(index=False))
