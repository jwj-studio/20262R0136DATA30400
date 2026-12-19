"""Exp49: evaluate the fully fine-tuned category and GNN encoders for retrieval."""
from full49 import *
@torch.inference_mode()
def evaluate(key,part):
 path=work/(key+'_'+part+'.npz')
 cache=np.load(out/part/'new.npz');rows,cc=cache['rows'],cache['c']
 if path.exists():
  with np.load(path) as f:assert np.array_equal(f['rows'],rows) and np.array_equal(f['c'],cc)
  return
 model=Full(key).cuda().eval()
 if key!='base':load_model(model,str(work/f'{key}.safetensors'))
 def encode(x):
  u,i,logits=model(x)
  if logits is None:return (u,)
  return u,i,logits[:,-500:].softmax(1).sqrt()
 D=[torch.cat(t) for t in zip(*(encode(x) for x in P.split(128)))]
 X=Q if part=='val' else gpu(np.load(src/'dense_tokens.npz')['q'])
 if part=='val':assert np.array_equal(rows,va)
 else:assert np.array_equal(rows,np.arange(20000,39858))
 feats=[];top=[];pairs=[];acc=[]
 for j in range(0,len(rows),64):
  r=rows[j:j+64];v=gpu(cc[j:j+64])
  q=encode(X[gpu(r)])
  ss=[a@b.T for a,b in zip(q,D)]
  if len(ss)>1:
   score=.5*(ss[0]+ss[1])+.05*ss[2]
   if part=='val':acc.append(q[2].argmax(1)==Y[gpu(r),-1])
  else:score=ss[0]
  if part=='val':
   top.append(score.topk(200,dim=1).indices.cpu().numpy())
   pairs.append(score[:,gpu(gold[va])])
  feats.append(torch.stack([z.gather(1,v) for z in [score,*ss[1:]]],2).cpu().numpy())
 s=np.vstack(feats);assert np.isfinite(s).all()
 if part=='val':
  t=np.vstack(top);g=gold[va,None]
  m=torch.cat(pairs);z=Y[gpu(va),-1];mask=(z[:,None]==z[None,:])&~torch.eye(len(z),device='cuda',dtype=torch.bool)
  pair=(m.diag()[:,None]-m)[mask]
  bm=np.load(src/'bm.npz')['c'][va]
  hy=utils.rrf([bm,t],[.5,.5],k=200,c=60)[0]
  if key=='base':assert np.array_equal(pool['c'][va],hy)
  info={'key':key,'same_pair':float(((pair>0).float()+.5*(pair==0).float()).mean()),'cat':float(torch.cat(acc).float().mean()) if acc else None}
  for name,x in [('dense',t),('hybrid',hy)]:
   for k in [10,100,200]:info[name+str(k)]=float((x[:,:k]==g).any(1).mean())
  log(info);(work/(key+'_metrics.json')).write_text(json.dumps(info,indent=2))
  np.save(work/(key+'_top.npy'),t)
 tmp=path.with_suffix('.tmp.npz');np.savez(tmp,rows=rows,c=cc,features=s);tmp.replace(path)
 log('complete',key,part)
evaluate(sys.argv[1],sys.argv[2])
