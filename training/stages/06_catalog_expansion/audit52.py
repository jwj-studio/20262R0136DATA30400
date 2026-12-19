"""Exp52 check: stability audit of the expanded-pool scores."""
from pathlib import Path
import sys
d=Path(__file__).resolve().parent
sys.argv=['score52','val']
src=(d/'score52.py').read_text(encoding='utf-8-sig')
exec(compile(src.split('scores=[];k=')[0],'score52','exec'))
import pandas as pd
from scipy.stats import binomtest
p=np.load(b/'pool.npz');gold=p['gold'][rows,None]
all_pred=np.zeros((len(rows),200,3))
for j in range(0,len(c),100):
 base=feats(j,200);ext=old[j:j+100]
 for typ,arr in enumerate((base,np.dstack([base,ext,z(ext)]))):
  for i in range(5):
   ix=fold[j:j+100]==i
   flat=arr[ix].reshape(-1,arr.shape[-1])
   for k,model in enumerate(models[i,typ]):
    all_pred[j:j+100,:,k][ix]+=.5*model.predict(flat,num_threads=4).reshape(-1,200)
all_pred+=.2*a[:,:,None]
ref=np.load(dest/'scored.npz')['scores']
assert np.max(abs(all_pred.mean(2)-ref))<1e-5
def hit(z,n):
 return (np.take_along_axis(c,idx(z[:,:n])[:,:10],1)==gold).any(1)
table=[]
for seed,z0 in zip([42,7,123,'mean'],[*all_pred.transpose(2,0,1),ref]):
 orig=hit(z0,140)
 for n in [160,180,200]:
  h=hit(z0,n);gain=sum(h&~orig);loss=sum(orig&~h)
  table.append([seed,n,sum(orig),sum(h),gain,loss,gain-loss,binomtest(gain,gain+loss).pvalue if gain+loss else 1])
frame=pd.DataFrame(table,columns='seed size before after gain loss net p'.split())
frame.to_csv(d/'expand52/stability.csv',index=False)
print(frame.to_string(index=False))
# Check independence of single-block ranking against truncating the cached candidate list.
orig_hit=hit(ref,140);new_hit=hit(ref,160)
r=idx(ref[:,:160]);pos=(np.take_along_axis(c,r,1)==gold)
labels=(c[:,140:160]==gold).any(1)
electra=np.vstack([np.load(dest/f'scores/electra{i}.npz')['y'][:,:20,:3].max(2) for i in range(0,len(rows),100)])
rob=np.vstack([np.load(dest/f'scores/rob{i}.npz')['flag'][:,:20] for i in range(0,len(rows),100)])
review=np.vstack([np.load(dest/f'scores/alt{i}.npz')['flag'][:,:20] for i in range(0,len(rows),100)])
truth=c[:,140:160]==gold
stats={'additional_truth':int(labels.sum()),'rob_evaluated':int((truth&rob).sum()),'alt_evaluated':int((truth&review).sum()),'final_hits':int((labels&new_hit).sum()),'final11to20':int((labels&pos[:,10:20].any(1)).sum()),'pushed_out':int((orig_hit&~new_hit).sum())}
print(stats)
import json
(d/'expand52/audit.json').write_text(json.dumps(stats,indent=2))
