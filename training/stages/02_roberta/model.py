"""Exp37: fine-tune the RoBERTa-large cross-encoder (same listwise objective) and score selected candidates."""
from pathlib import Path
import os,sys,json,hashlib,time
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np,torch
from torch.nn import functional as F
from transformers import RobertaForSequenceClassification,get_cosine_schedule_with_warmup
from safetensors.torch import save_model,load_model
out=Path(__file__).resolve().parent
src=out.parent/'36_bert_electra_only'
sys.path.insert(0,str(src.parents[1]))
import utils
utils.set_seed(42)
clock=time.monotonic()
def log(*x):print(round(time.monotonic()-clock),*x,flush=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for name,digest in json.loads((out/'inputs.json').read_text()).items():assert sha(out.parent/name)==digest
assert sha(out/'base/model.safetensors')=='047c85f0b96269cd62e6f732644f067004eebd95af5b5d35965ae2528f13bf38'
data=np.load(src/'pool.npz')
fit,va,gold,c=data['fit'],data['va'],data['gold'],data['c']
def gpu(x):return torch.as_tensor(x,dtype=torch.long,device='cuda')
with np.load(out/'inputs.npz') as z:Q,P=gpu(z['q']),gpu(z['p'])
ql=Q.ne(1).sum(1);pl=P.ne(1).sum(1)
net,info=RobertaForSequenceClassification.from_pretrained(out/'base',num_labels=1,attn_implementation='sdpa',local_files_only=True,output_loading_info=True)
assert not [k for k in info['missing_keys'] if not k.startswith('classifier.')],info
assert not info['mismatched_keys']
net.cuda()
log('model',sum(x.numel() for x in net.parameters()),torch.cuda.get_device_name(),info['missing_keys'])
def logits(i,j,k):
    pos=torch.arange(k,device='cuda')[None,:]
    m=ql[i,None]+1;end=m+pl[j,None]+2
    x=torch.where(pos<m,Q[i[:,None],(pos-1).clamp(0,259)],P[j[:,None],(pos-m-2).clamp(0,179)])
    x=torch.where(pos==0,0,torch.where((pos==m)|(pos==m+1)|(pos==end),2,torch.where(pos>end,1,x)))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return net(input_ids=x,attention_mask=(pos<=end).long()).logits.flatten().float()
path=out/'roberta_ce.safetensors'
def train():
    if path.exists():return
    net.train()
    opt=torch.optim.AdamW(net.parameters(),lr=1e-5,weight_decay=.01,fused=True)
    n=len(fit);steps=2*(n//8)
    sched=get_cosine_schedule_with_warmup(opt,steps//10,steps)
    state=out/'resume.pt'
    first=0
    if state.exists():
        ck=torch.load(state,map_location='cpu',weights_only=True,mmap=True)
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched'])
        torch.cuda.set_rng_state(ck['gpu']);first=ck['next'];del ck
    rng=np.random.default_rng(137)
    posw=torch.tensor(2.,device='cuda')
    pool=np.stack([row[row!=g][:150] for row,g in zip(c[fit],gold[fit])])
    for epoch in range(2):
        g=np.load(src/f'bert_groups_{epoch}.npy')
        expected=np.column_stack([gold[fit]]+[pool[np.arange(n),rng.integers(lo,hi,n)] for lo,hi in [(0,2),(2,5),(5,10),(10,20),(20,40),(40,80),(80,150)]])
        assert np.array_equal(g,expected)
        order=rng.permutation(n)
        total=0.;count=0
        sizes=(ql[gpu(fit),None]+pl[gpu(g)]+4).max(1).values.cpu().numpy()
        for j in range(0,n,8):
            if epoch*n+j<first:continue
            opt.zero_grad(set_to_none=True)
            for a in order[j:j+8]:
                q=gpu(np.full(8,fit[a]));p=gpu(g[a])
                k=(int(sizes[a])+7)//8*8
                y=logits(q,p,k).view(1,8)
                target=torch.zeros_like(y);target[0,0]=1
                loss=(F.cross_entropy(y,torch.zeros(1,dtype=torch.long,device='cuda'))+.15*F.binary_cross_entropy_with_logits(y,target,pos_weight=posw))/8
                loss.backward();total+=loss.item()*8;count+=1
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();sched.step()
            if j%400==0 or j+8==n:log(epoch+1,j+8,round(total/count,6),int(torch.cuda.max_memory_allocated()/1e6))
            if (j+8)%6000==0:
                tmp=out/'partial.pt'
                torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),gpu=torch.cuda.get_rng_state(),next=epoch*n+j+8),tmp)
                tmp.replace(state)
    tmp=path.with_suffix('.tmp')
    save_model(net,str(tmp));tmp.replace(path)
    log('saved',sha(path))
@torch.inference_mode()
def score(mode):
    load_model(net,str(path));net.eval()
    key=sha(path)
    rows=np.r_[va,np.arange(len(gold),len(Q))]
    dest=out/'scores';dest.mkdir(exist_ok=True)
    for start in range(0 if mode=='val' else 2000,2000 if mode=='val' else len(rows),100):
        r=rows[start:start+100];v=c[r,:100]
        with np.load(src/f'scores/bert{start}.npz') as z:
            assert np.array_equal(v,z['c'])
            flag=z['y'][:,:,1].astype(bool)
        assert np.all(flag.sum(1)==50)
        file=dest/f'rob{start}.npz'
        if file.exists():
            with np.load(file) as z:assert z['sha'].item()==key and np.array_equal(v,z['c']) and np.array_equal(z['flag'],flag)
            continue
        i=gpu(np.repeat(r,50));j=gpu(v[flag])
        lens=ql[i]+pl[j]+4
        order=lens.argsort(descending=True)
        sizes=lens[order].cpu().numpy()
        y=torch.empty(len(i),device='cuda')
        for t in range(0,len(i),48):
            ix=order[t:t+48]
            y[ix]=logits(i[ix],j[ix],(int(sizes[t])+7)//8*8)
        s=y.cpu().numpy().reshape(-1,50)
        assert np.isfinite(s).all()
        a=np.broadcast_to(s.min(1,keepdims=True)-1,v.shape).copy()
        a[flag]=s.ravel()
        tmp=file.with_suffix('.tmp.npz')
        np.savez(tmp,sha=key,c=v,flag=flag,s=a)
        tmp.replace(file)
        log(mode,start+len(r),int(torch.cuda.max_memory_allocated()/1e6))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='train':train()
    else:
        assert mode in ['val','test']
        score(mode)
    log('complete')
