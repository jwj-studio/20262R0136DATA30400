"""Exp37: score the ELECTRA shortlist with frozen RoBERTa-large."""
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
@torch.inference_mode()
def score(mode):
    load_model(net,str(path));net.eval()
    key=sha(path)
    rrf=data['s']
    rows=np.r_[va,np.arange(len(gold),len(Q))]
    dest=out/'scores';dest.mkdir(exist_ok=True)
    for start in range(0 if mode=='val' else 2000,2000 if mode=='val' else len(rows),100):
        r=rows[start:start+100];v=c[r,:100]
        with np.load(src/f'scores/electra{start}.npz') as z:
            assert np.array_equal(v,z['c'])
            el=z['y'][:,:,:3]
        def norm(x):
            return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1e-6)
        score=.65*norm(el.max(2))+.20*norm(el[:,:,0])+.15*norm(rrf[r,:100])
        pos=(-score).argsort(1,kind='stable')[:,:50]
        flag=np.zeros(v.shape,bool)
        np.put_along_axis(flag,pos,True,1)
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
    score('test')
