"""Exp39: evaluate multi-view and category-aware retrievers on validation."""
from learn import *
from transformers import AutoTokenizer
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import KFold
tok=AutoTokenizer.from_pretrained(src/'bert',local_files_only=True)
tok.truncation_side='left'
v=np.zeros((len(va),192),np.int32)
for n,i in enumerate(va):
 pieces=tok([utils.clean_text(r['text']) for r in T[i]['reviews']],truncation=True,max_length=37,add_special_tokens=False)['input_ids']
 row=[101]
 for u in pieces:row.extend(u+[102])
 v[n,:len(row)]=row
tail=gpu(v)
bm=np.load(src/'bm.npz')['c'][va];g=gold[va]
folds=list(KFold(5,shuffle=True,random_state=42).split(va))
pool_c=pool['c'][va,:100];stats=[];refs={};tab=pd.DataFrame({'query_id':[T[i]['query_id'] for i in va]})
def ranks(c):
 same=c==g[:,None]
 return np.where(same.any(1),same.argmax(1)+1,201)
def metric(key,which,dc):
 hy=utils.rrf([bm,dc],[.5,.5],k=200,c=60)[0]
 if key=='base' and which=='head':
  assert np.array_equal(pool['c'][va],hy)
  log('original 200 ranks matched')
 outkey=key+'_'+which
 np.savez(out/(outkey+'.npz'),dense=dc,hybrid=hy)
 dr,hr=ranks(dc),ranks(hy)
 tab[outkey+'_dense']=dr;tab[outkey+'_hybrid']=hr
 if key=='base':refs[which]=hr
 d=(hr<=100).astype(int)-(refs[which]<=100)
 w,l=int(sum(d>0)),int(sum(d<0))
 stats.append([key,which,*[(r<=k).mean() for r in (dr,hr) for k in (10,100,200)],w,l,w-l,binomtest(w,w+l).pvalue if w+l else 1,[int(d[ix].sum()) for _,ix in folds]])
 log(outkey,'R10/100 dense, hybrid',*[(r<=k).mean() for r in (dr,hr) for k in (10,100)],w,l)
 pd.DataFrame(stats,columns='model input dense10 dense100 dense200 hybrid10 hybrid100 hybrid200 wins losses net p folds'.split()).to_csv(out/'retrieval.csv',index=False)
 tab.to_csv(out/'ranks.csv',index=False)
def combine(a,b):return (a+b)*.5
@torch.inference_mode()
def evaluate(mode):
 path=out/f'{mode}.safetensors'
 if mode!='base' and not path.exists():raise FileNotFoundError(path)
 net=Model(mode).cuda().eval()
 if mode!='base':load_model(net,str(path))
 docs=[];slots=[];divs=[];same=[];token=[];hit=[]
 for x in P.split(128):
  a,h=net.encode(x)
  docs.append(a)
  if mode=='latent':
   u,div=net.product(x,h);slots.append(u)
   mask=(x!=0)&(x!=101)&(x!=102)
   w=net.head(h).transpose(1,2).masked_fill(~mask[:,None,:],-1e4).softmax(2)
   ix=w.argmax(2).sort(1).values
   token.append(1+(ix[:,1:]!=ix[:,:-1]).sum(1))
   pair=torch.triu_indices(4,4,1,device='cuda')
   m=F.normalize(w,dim=-1)
   divs.append((m@m.transpose(1,2))[:,pair[0],pair[1]])
   same.append((u@u.transpose(1,2))[:,pair[0],pair[1]])
 D=torch.cat(docs)
 if mode=='latent':
  S=torch.cat(slots)
  diag={'mean_distinct_peak_positions':torch.cat(token).float().mean().item(),'attention_cosine':torch.cat(divs).mean().item(),'vector_cosine':torch.cat(same).mean().item()}
  log(diag)
 if mode=='joint':
  db=[b.softmax(1).sqrt() for b in net.head(D).split(dims,1)]
  info=[];docacc=[(x[gpu(g)].argmax(1)==Y[gpu(va),k]).float().mean().item() for k,x in enumerate(db)]
 for which in ('head','avg'):
  ranked={};selected={}
  for j in range(0,len(va),64):
   r=va[j:j+64]
   def scores(x):
    a,h=net.encode(x)
    orig=a@D.T
    if mode=='base':return dict(base=orig)
    if mode=='joint':
     qa=[b.softmax(1).sqrt() for b in net.head(a).split(dims,1)]
     if which=='head':info.append(torch.stack([b.argmax(1) for b in qa],1))
     sim=sum(z@b.T for z,b in zip(qa,db))*.25
     return dict(joint=orig,joint_soft=orig+.05*sim)
    q,mask=net.reviews(x,h)
    lat=match(q,mask,S)
    if which=='head':
     vals=q@S[gpu(g[j:j+len(r)])].transpose(1,2)
     hit.append(vals.argmax(-1)[mask])
    return dict(latent_global=orig,latent_only=lat,latent=combine(orig,lat))
   s=scores(Q[gpu(r)])
   if which=='avg':
    t=scores(tail[j:j+len(r)])
    s={k:combine(y,t[k]) for k,y in s.items()}
   for k,y in s.items():
    assert torch.isfinite(y).all()
    selected.setdefault(k,[]).append(y.gather(1,gpu(pool_c[j:j+len(r)])).cpu().numpy())
    ranked.setdefault(k,[]).append(y.topk(200,dim=1).indices.cpu().numpy().astype(np.int32))
  for k,x in ranked.items():
   np.save(out/f'{k}_{which}_fixed.npy',np.vstack(selected[k]))
   metric(k,which,np.vstack(x))
 if mode=='joint':
  qacc=(torch.cat(info)==Y[gpu(va)]).float().mean(0).cpu().tolist()
  log('category',qacc,docacc)
  pd.DataFrame(dict(classes=dims,query=qacc,product=docacc)).to_csv(out/'classification.csv',index=False)
 if mode=='latent':
  choices=torch.cat(hit)
  diag['reviews_by_best_slot_gold']=(choices.bincount(minlength=4)/len(choices)).tolist()
  (out/'attention.json').write_text(json.dumps(diag,indent=2))
for mode in ['base','joint','latent']:
 evaluate(mode)
 torch.cuda.empty_cache()
log('complete')

