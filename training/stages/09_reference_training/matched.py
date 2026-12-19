"""Exp71: score document candidates matched through training reviews."""
from settings import *
from trainqueue import run,waitfor
def prepare():
 f=np.load('pool69.npz')
 bm=np.load('base68.npz')['c'];dense=np.load('dense67.npz')['c']
 v=utils.rrf([bm,dense],[.5,.5],k=120,c=60)[0]
 assert np.array_equal(v[:,:80],f['base'])
 print('120-doc RRF recall',float((v==gold[va,None]).any(1).mean()),flush=True)
 np.save('matched.npy',v)
def doc():
 from ce70 import net0,gpu,z
 from score70 import predict
 v=np.load('matched.npy')
 a=np.load('document70.npz')
 pre=np.full((len(va),50000),np.nan,np.float32)
 pre[a['rows'],a['items']]=a['scores']
 u=take(pre,v)
 rr,j=np.nonzero(~np.isfinite(u));di=v[rr,j]
 print('extra CE',len(rr),flush=True)
 u[rr,j]=predict('extra71',net0(),gpu(z['q']),gpu(np.load(b/'products.npy')),rr,di,512)
 assert np.isfinite(u).all()
 np.save('matched_el.npy',u)
def rob():
 import torch
 sys.path.insert(0,str(b.parent/'37_roberta'))
 import model as m
 from prep import build_salience_query_ce,AutoTokenizer,train
 m.load_model(m.net,str(m.path));m.net.eval()
 z=data()
 tok=AutoTokenizer.from_pretrained(m.out/'base',local_files_only=True)
 text=[build_salience_query_ce({'reviews':[train[i]['reviews'][t] for t in z['o'][i,:3]]},215) for i in va]
 ids=tok(text,add_special_tokens=False,max_length=260,padding='max_length',truncation=True,return_tensors='np')['input_ids']
 m.Q[m.gpu(va)]=m.gpu(ids);m.ql[m.gpu(va)]=m.gpu((ids!=1).sum(1))
 v=np.load('matched.npy');el=np.load('matched_el.npy')
 sel=np.column_stack([(-el[:,:80]).argsort(1)[:,:32],80+(-el[:,80:]).argsort(1)[:,:12]])
 docs=take(v,sel)
 a=np.load('roberta71.npz')
 pre=np.full((len(va),50000),np.nan,np.float32)
 pre[a['rows'],a['items']]=a['scores']
 out=take(pre,docs)
 rr,cols=np.nonzero(~np.isfinite(out))
 i=m.gpu(va[rr]);k=m.gpu(docs[rr,cols])
 lens=m.ql[i]+m.pl[k]+4
 order=lens.argsort(descending=True);sizes=lens[order].cpu().numpy()
 y=torch.empty(len(i),device='cuda')
 with torch.inference_mode():
  for j in range(0,len(i),48):
   ix=order[j:j+48]
   y[ix]=m.logits(i[ix],k[ix],(int(sizes[j])+7)//8*8)
   if j%4800==0:m.log('extra rob',j,len(i))
 out[rr,cols]=y.cpu().numpy()
 assert np.isfinite(out).all()
 np.savez('matched_rob.npz',docs=docs,scores=out)
def rank():
 sys.argv.append('rob')
 import combine71 as m
 v=np.load('matched.npy')
 el=np.load('matched_el.npy')
 w=np.load('matched_rob.npz')
 m.ce[np.arange(len(va))[:,None],v]=el
 m.ro[np.arange(len(va))[:,None],w['docs']]=w['scores']
 m.chosen=np.stack([w['docs']]*2)
 x,ends=m.feat(v,0,doc_only=True)
 X=x[:,:,:ends[0]]
 # Extra features beyond the document signals are never used for this baseline.
 preds=[]
 for seed in [42,7,123]:
  yhat=np.zeros(v.shape,np.float32)
  for no,(a,h) in enumerate(m.KFold(5,shuffle=True,random_state=71).split(va)):
   labels=(v[a]==gold[va[a],None]).astype(np.int32)
   rng=np.random.default_rng(seed+no)
   sh=rng.random(labels.shape).argsort(1)
   model=m.lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=seed+no,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=5)
   model.fit(np.take_along_axis(X[a],sh[:,:,None],1).reshape(-1,X.shape[2]),take(labels,sh).ravel(),group=[120]*len(a))
   yhat[h]=model.booster_.predict(X[h].reshape(-1,X.shape[2]),num_threads=5).reshape(-1,120)
  preds.append(yhat)
 np.save('matched71.npy',preds)
 ok=(take(v,(-np.mean(preds,0)).argsort(1)[:,:10])==gold[va,None]).any(1)
 print('matching 120 budget',int(ok.sum()),ok.mean())
 np.save('matched71_hits.npy',ok)
if __name__=='__main__':
 if len(sys.argv)>1:globals()[sys.argv[1]]()
 else:
  prepare()
  waitfor('ce70.log','bi69.log',300)
  waitfor('score70.log','ce70.log',2500)
  waitfor('rob71.log','score70.log',2400)
  waitfor('roberta71.npz','rob71.log',2000)
  for mode in ['doc','rob','rank']:run('matched_'+mode,['matched.py',mode])
  print('done')

