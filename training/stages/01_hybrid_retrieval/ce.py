"""Exp36 reranking: fine-tune ELECTRA/BERT cross-encoders with listwise softmax CE + 0.15 BCE (gold + 7 rank-stratified negatives)."""
from pathlib import Path
import os,sys,hashlib,time,math
os.environ['HF_HUB_OFFLINE']='1'
import torch,numpy as np
from torch.nn import functional as F
from transformers import AutoConfig,AutoModelForSequenceClassification,ElectraModel,BertModel,get_cosine_schedule_with_warmup
from safetensors.torch import save_model,load_model
from types import MethodType
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]))
import utils
start=time.monotonic()
def log(*v):print(round(time.monotonic()-start),*v,flush=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
def sdpa(self,hidden_states,attention_mask=None,**kw):
    assert self.position_embedding_type=='absolute' and kw.get('head_mask') is None and kw.get('encoder_hidden_states') is None and not kw.get('output_attentions')
    b,t,d=hidden_states.shape
    def proj(layer):return layer(hidden_states).view(b,t,self.num_attention_heads,self.attention_head_size).transpose(1,2)
    z=F.scaled_dot_product_attention(proj(self.query),proj(self.key),proj(self.value),attn_mask=attention_mask.eq(0) if attention_mask is not None else None,dropout_p=self.dropout.p if self.training else 0.)
    return z.transpose(1,2).reshape(b,t,d),None
def build(tag):
    assert tag in ('bert','electra')
    utils.set_seed(42)
    checkpoint=out/'electra_base'
    cfg=AutoConfig.from_pretrained(checkpoint,num_labels=1,local_files_only=True)
    if tag=='bert':
        assert sha(out/'bert/model.safetensors')=='68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3'
        encoder,info=BertModel.from_pretrained(out/'bert',add_pooling_layer=False,local_files_only=True,attn_implementation='eager',output_loading_info=True)
    else:
        assert sha(checkpoint/'pytorch_model.bin')=='ff381b988006468d184eb8c1c090be15553155daa960587e8d86465969f1a0c1'
        encoder,info=ElectraModel.from_pretrained(checkpoint,local_files_only=True,weights_only=True,attn_implementation='eager',output_loading_info=True)
    assert not info['missing_keys']
    utils.set_seed(42)
    net=AutoModelForSequenceClassification.from_config(cfg,attn_implementation='eager')
    net.electra.load_state_dict(encoder.state_dict(),strict=True)
    for layer in net.electra.encoder.layer:
        unit=layer.attention.self
        unit.forward=MethodType(sdpa,unit)
    return net.cuda()
def batch(q,p,k=512):
    pos=torch.arange(k,device='cuda')[None,:]
    m=q.ne(0).sum(1,keepdim=True)+1
    end=m+p.ne(0).sum(1,keepdim=True)+1
    x=torch.where(pos<m,q[:,(pos[0]-1).clamp(0,299)],p.gather(1,(pos-m-1).clamp(0,204)))
    x=torch.where(pos==0,101,torch.where((pos==m)|(pos==end),102,torch.where(pos>end,0,x)))
    return dict(input_ids=x,attention_mask=(pos<=end).long(),token_type_ids=((pos>m)&(pos<=end)).long())
def logits(net,q,p,k):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return net(**batch(q,p,k)).logits.flatten().float()
def train(tag):
    data=np.load(out/'pool.npz')
    fit=data['fit'];gold=data['gold'][fit]
    pool=data['c'][fit]
    assert not np.intersect1d(fit,data['va']).size
    candidates=np.stack([row[row!=g][:150] for row,g in zip(pool,gold)])
    assert len(fit)==18000 and not (candidates==gold[:,None]).any()
    P=gpu(np.load(out/'products.npy'));Q=gpu(np.load(out/'train_q.npy'))
    epochs=3 if tag=='electra' else 2
    net=build(tag)
    net.train()
    opt=torch.optim.AdamW(net.parameters(),lr=2e-5,weight_decay=.01,fused=True)
    steps=epochs*(len(fit)//8)
    sched=get_cosine_schedule_with_warmup(opt,int(.10*steps),steps)
    rng=np.random.default_rng(42 if tag=='electra' else 137)
    posw=torch.tensor(3.,device='cuda')
    path=out/(tag+'_ce.safetensors')
    if path.exists():return
    state=out/(tag+'_resume.pt')
    first=0
    if state.exists():
        ck=torch.load(state,map_location='cpu',weights_only=True)
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched'])
        rng.bit_generator.state=ck['rng'];torch.cuda.set_rng_state(ck['gpu']);first=ck['next']
        del ck
    for epoch in range(first,epochs):
        n=len(fit)
        groups=np.column_stack([gold]+[candidates[np.arange(n),rng.integers(lo,hi,n)] for lo,hi in [(0,2),(2,5),(5,10),(10,20),(20,40),(40,80),(80,150)]])
        assert (np.diff(np.sort(groups,1),axis=1)>0).all()
        np.save(out/f'{tag}_groups_{epoch}.npy',groups)
        order=rng.permutation(n)
        total=0.
        for j in range(0,n,8):
            opt.zero_grad(set_to_none=True)
            for t in [j,j+4]:
                ix=order[t:t+4]
                q=Q[gpu(fit[ix])].repeat_interleave(8,dim=0)
                p=P[gpu(groups[ix].ravel())]
                y=logits(net,q,p,512).reshape(4,8)
                target=torch.zeros_like(y);target[:,0]=1.
                loss=(F.cross_entropy(y,torch.zeros(4,device='cuda',dtype=torch.long))+.15*F.binary_cross_entropy_with_logits(y,target,pos_weight=posw))*.5
                loss.backward();total+=loss.item()*8
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();sched.step()
            if j%800==0 or j+8==n:log(tag,epoch+1,j+8,round(total/(j+8),6),int(torch.cuda.max_memory_allocated()/1e6))
        tmp=state.with_suffix('.partial')
        torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),rng=rng.bit_generator.state,gpu=torch.cuda.get_rng_state(),next=epoch+1),tmp)
        tmp.replace(state)
    tmp=path.with_suffix('.partial')
    save_model(net,str(tmp));tmp.replace(path)
    log('done',tag,sha(path))
if __name__=='__main__':train(sys.argv[1])
