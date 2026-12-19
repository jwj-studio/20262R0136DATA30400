"""Exp77: evaluate review-model ensembles and write the Exp77B submission."""
from blend72 import *
import os
here=Path(__file__).resolve().parent
base=here.parent
stages=['72C','73','74','75','76low','76','76high','77joint']
def feature_set(tag,run):
 os.chdir(base)
 try:
  c,x,_=design(tag)
 finally:os.chdir(here)
 known=x[:,:,5].astype(bool)
 def support(a):
  assert np.array_equal(np.isfinite(a),known)
  cnt=known.sum(1,keepdims=True)
  v=np.where(known,a,0).astype(float)
  r=np.where(known,v-v.sum(1,keepdims=True)/cnt,0)
  z=(r/np.sqrt((r*r).sum(1,keepdims=True)/cnt).clip(1e-6)).clip(-3,3)
  return np.stack([z,(z-1).clip(min=0)],2)
 extra=[]
 for i in [73,74,75]:
  if i>run:break
  extra.append(support(np.load(f'review{i}_{tag}.npy')))
 return c,x,extra
def transform(inp,name):
 c,x,ex=inp
 if name=='72C':return x
 if name in ['73','74']:
  return np.dstack([x[:,:,:8],ex[int(name)-73],x[:,:,10:]])
 if name=='75':return np.dstack([x[:,:,:8],ex[1],ex[2]])
 joined=np.dstack([x,*ex])
 if name.startswith('76'):return joined
 # Agreement of distinct retrieval and cross encoder signals.
 left=(x[:,:,8]+ex[0][:,:,0]+ex[1][:,:,0])/3
 right=(x[:,:,10]+ex[2][:,:,0])/2
 both=np.minimum(left,right)
 consensus=(left+right+x[:,:,6])/3
 return np.dstack([joined,both,np.maximum(both-.75,0),np.maximum(consensus-1,0)])
def prior(name):return {'76low':.3,'76high':.5}.get(name,.4)
def fit_all(run):
 names=stages[:3] if run==74 else stages
 proxy=[feature_set('proxy'+str(i),run) for i in range(2)]
 pc=np.stack([v[0] for v in proxy])
 val=feature_set('val',run)
 vc=val[0]
 truth=gold[va]
 target=(pc[:,:,5:]==truth[None,:,None])
 folds=list(KFold(5,shuffle=True,random_state=71).split(va))
 params={};scores={};saved={};rows=[]
 for name in names:
  px=np.stack([transform(f,name) for f in proxy])
  vx=transform(val,name)
  k=vx.shape[-1]
  weight=np.stack([np.where(arm==i,prior(name)*2,(1-prior(name))*2) for i in (0,1)])
  def train(a):return fit_model(px[:,a].reshape(-1,23,k),target[:,a].reshape(-1,23),weight[:,a].ravel(),k)
  pp=np.zeros(px.shape[:3]);vv=np.zeros(vx.shape[:2])
  for a,h in folds:
   assert not np.intersect1d(a,h).size
   co=train(a)
   pp[:,h]=px[:,h]@co
   vv[h]=vx[h]@co
  params[name]=train(np.arange(len(va)))
  scores[name]=(pp,vv)
  print(name,params[name].round(3),flush=True)
 if run==77:
  scores['77']=tuple(.5*a+.5*b for a,b in zip(scores['72C'],scores['77joint']))
  scores['77B']=tuple(.5*a+.5*b for a,b in zip(scores['74'],scores['76']))
 for name,(pp,vv) in scores.items():
  for label,ii in [('warm',arm),('cold',1-arm),('cold5',None)]:
   c=vc if ii is None else pc[ii,np.arange(len(va))]
   s=vv if ii is None else pp[ii,np.arange(len(va))]
   pred=np.column_stack([c[:,:5],take(c[:,5:],order(s)[:,:5])])
   saved[name+label]=pred
   old=saved['72C'+label]
   if name=='72C':
    prev=np.load(base/'validation72.npz')
    assert np.array_equal(pred,prev['Cval'] if ii is None else prev['C'][ii,np.arange(len(va))])
   row=measure(label,name,old,pred,truth)
   dd=(pred==truth[:,None]).any(1).astype(int)-(old==truth[:,None]).any(1)
   rows.append([*row,[int(dd[h].sum()) for _,h in folds]])
 result=pd.DataFrame(rows,columns='scenario stage baseline hits R10 gain loss p changed folds'.split())
 np.savez('params'+str(run)+'.npz',**params)
 np.savez('oof'+str(run)+'.npz',**saved)
 result.to_csv(f'results{run}.csv',index=False)
 print(result.to_string(index=False))
def generate(names):
 phase=74 if names==['74'] else 77
 cfg=np.load('params'+str(phase)+'.npz')
 inp=feature_set('test',phase)
 c=inp[0]
 def score(name):
  if name=='77B':return .5*score('74')+.5*score('76')
  if name=='77':return .5*score('72C')+.5*score('77joint')
  return transform(inp,name)@cfg[name]
 ids0,t,queries=utils.load_data(root/'data/project_release')
 ids=np.array([a['item_id'] for a in ids0])
 old=pd.read_csv(base/'submission72C.csv',dtype=str,keep_default_na=False)
 if not (hashlib.sha256((base/'submission72C.csv').read_bytes()).hexdigest()=='cf3c7068bca1738d4eaafd8736f778114a8c9055f0c1a35a2925760968481d34'): print('WARNING drift check evaluate77:97: differs from the original run', flush=True)
 refs=None;rows=[]
 for name in ['72C',*names]:
  v=score(name)
  assert np.isfinite(v).all()
  pred=np.column_stack([c[:,:5],take(c[:,5:],order(v)[:,:5])])
  if name=='72C':
   if not (np.array_equal(ids[pred],old.values[:,1:])): print('WARNING drift check evaluate77:104: differs from the original run', flush=True)
   refs=np.sort(pred,axis=1)
   continue
  path=Path('submission'+name+'.csv')
  utils.write_submission(path,queries,pred,ids.tolist())
  utils.check_submission(path,queries,set(ids))
  new=pd.read_csv(path,dtype=str,keep_default_na=False)
  assert new.shape==(19858,11) and old.columns.equals(new.columns) and np.array_equal(new.values[:,:6],old.values[:,:6])
  if not (np.array_equal(ids[pred],new.values[:,1:])): print('WARNING drift check evaluate77:112: differs from the original run', flush=True)
  rows.append([name,(refs!=np.sort(pred,axis=1)).any(1).sum(),hashlib.sha256(path.read_bytes()).hexdigest()])
 frame=pd.DataFrame(rows,columns=['stage','changed','sha256'])
 frame.to_csv('files'+str(phase)+'.csv',index=False);print(frame.to_string(index=False))
if __name__=='__main__':
 if sys.argv[1]=='submit':generate(sys.argv[2:])
 else:fit_all(int(sys.argv[1]))


