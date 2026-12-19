"""Exp36 retrieval: contrastive BERT bi-encoder (symmetric InfoNCE, mined hard negatives) and BM25+dense RRF pool.npz."""
from prep import *
from transformers import BertModel,get_linear_schedule_with_warmup
from torch.nn import functional as F
from safetensors.torch import save_model,load_model
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def log(*x):print(round(time.time()-t0),*x,flush=True)
bert=out/'bert'
assert sha(bert/'model.safetensors')=='68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3'
assert sha(out/'electra_base/pytorch_model.bin')=='ff381b988006468d184eb8c1c090be15553155daa960587e8d86465969f1a0c1'
tok=AutoTokenizer.from_pretrained(bert,local_files_only=True)
split=utils.make_splits(len(train),n_val=2000,seed=42)
fit,va=map(np.asarray,(split['fit'],split['val']))
ids={x['item_id']:i for i,x in enumerate(catalog)}
gold=np.array([ids[x['item_id']] for x in train])
assert len(set(gold))==20000
allq=train+test
def gpu(x):return torch.as_tensor(x,dtype=torch.long,device='cuda')
def enc(xs,k):
    return np.concatenate([tok(xs[i:i+1024],truncation=True,padding='max_length',max_length=k,return_tensors='np')['input_ids'].astype(np.int32) for i in range(0,len(xs),1024)])
if not (out/'dense_tokens.npz').exists():
    log('tokenize',torch.cuda.get_device_name())
    p=enc([utils.product_text(x) for x in catalog],192)
    q=np.zeros((len(allq),192),np.int32)
    for start in range(0,len(allq),512):
        batch=allq[start:start+512]
        pieces=tok([utils.clean_text(r['text']) for x in batch for r in x['reviews']],truncation=True,max_length=37,add_special_tokens=False)['input_ids']
        for j in range(len(batch)):
            row=[101]
            for part in pieces[j*5:j*5+5]:row.extend(part+[102])
            q[start+j,:len(row)]=row
    np.savez(out/'dense_tokens.npz',p=p,q=q)
with np.load(out/'dense_tokens.npz') as b:P,Q=gpu(b['p']),gpu(b['q'])
net,info=BertModel.from_pretrained(bert,local_files_only=True,add_pooling_layer=False,attn_implementation='sdpa',output_loading_info=True)
assert not info['missing_keys']
net.cuda()
def emb(x):
    m=x.ne(0)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=net(input_ids=x,attention_mask=m).last_hidden_state
    return F.normalize((h.float()*m.unsqueeze(-1)).sum(1),dim=-1)
@torch.inference_mode()
def score(rows,k):
    net.eval()
    docs=torch.cat([emb(x) for x in P.split(160)])
    scores=[];indexes=[]
    for z in Q[gpu(rows)].split(160):
        s,c=(emb(z)@docs.T).topk(k,dim=1)
        indexes.append(c.cpu().numpy().astype(np.int32));scores.append(s.cpu().numpy())
    return np.vstack(indexes),np.vstack(scores)
def stage(name,epochs,bs,lr,neg=None):
    path=out/(name+'.safetensors')
    if path.exists():load_model(net,str(path));return
    rng=np.random.default_rng(42)
    net.train();utils.set_seed(42)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,fused=True)
    n=epochs*math.ceil(len(fit)/bs)
    sch=get_linear_schedule_with_warmup(opt,n//10,n)
    for epoch in range(epochs):
        order=rng.permutation(len(fit));total=0.
        for j in range(0,len(order),bs):
            ix=order[j:j+bs];r=fit[ix];g=gold[r];m=len(g)
            v=[Q[gpu(r)],P[gpu(g)]]
            if neg is not None:
                a=neg[ix,rng.integers(0,10,len(ix))]
                assert np.all(a!=g)
                v.append(P[gpu(a)])
            opt.zero_grad(set_to_none=True)
            y=emb(torch.cat(v));sc=y[:m]@y[m:].T/.04
            if neg is not None:
                sc[:,m:]=sc[:,m:].masked_fill(gpu(g)[:,None].eq(gpu(a)[None,:]),-1e4)
            target=torch.arange(m,device='cuda')
            loss=(F.cross_entropy(sc,target)+F.cross_entropy(sc[:,:m].T,target))/2
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();sch.step()
            total+=loss.item()*m
            if j%(bs*100)==0 or j+m==len(fit):log(name,epoch+1,j+m,round(total/(j+m),5))
    tmp=path.with_suffix('.tmp')
    save_model(net,str(tmp));tmp.replace(path)
    log('saved',name,sha(path))
stage('bert_dense_warm',3,48,2e-5)
if not (out/'mined.npy').exists():
    a,_=score(fit,24)
    hard=np.array([[v for v in row if v!=g][:10] for row,g in zip(a,gold[fit])])
    np.save(out/'mined.npy',hard)
stage('bert_dense',2,32,1e-5,np.load(out/'mined.npy'))
dc,ds=score(np.arange(len(allq)),200)
np.savez(out/'dense.npz',c=dc,s=ds)
with np.load(out/'bm.npz') as b:bc,bs=b['c'],b['s']
assert dc.shape==bc.shape==(39858,200)
def metric(key,c):
    log(key,[float((c[va,:k]==gold[va,None]).any(1).mean()) for k in [1,10,50,100,200]])
metric('bm25',bc);metric('bert',dc)
c,s=utils.rrf([bc,dc],[.5,.5],k=200,c=60)
metric('rrf',c)
assert (np.diff(np.sort(c,1),axis=1)>0).all()
np.savez(out/'pool.npz',c=c,s=s,fit=fit,va=va,gold=gold)
log('complete')
