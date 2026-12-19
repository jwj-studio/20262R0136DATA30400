"""Exp56 check: seed stability audit of the rankers."""
from pathlib import Path
d=Path(__file__).resolve().parent
exec(compile((d/'audit52.py').read_text(encoding='utf-8-sig').split('table=[]')[0],'audit52','exec'))
w=d/'review55'
results=[]
base=all_pred[:,:160].transpose(2,0,1)
def report(name,pred):
 delta=np.stack([hit(z,160).astype(int)-hit(y,160) for z,y in zip(pred,base)])
 dif=hit(pred.mean(0),160).astype(int)-hit(ref,160)
 assert np.array_equal(hit(base.mean(0),160),hit(ref,160))
 results.append([name,*delta.sum(1).tolist(),int(dif.sum()),float(delta.sum(1).mean())])
for tag in ['mean55','attention55','mean56','attention56']:
 s=np.load(w/f'seeds_{tag}.npy')
 for i in [5,10,20]:report(f'{tag}_{i}',base+.01*i*s)
for key in ['control','mean55','attention55','mean56','attention56','both']:
 f=w/f'rank_seeds_{key}.npy'
 if f.exists():
  s=np.load(f);report('rank_'+key,s);report('rank_'+key+'_mix',(s+base)*.5)
df=pd.DataFrame(results,columns='method seed42 seed7 seed123 ensemble_net mean_seed_net'.split())
df.to_csv(w/'stability.csv',index=False);print(df.to_string(index=False))
