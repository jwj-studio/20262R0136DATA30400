"""Exp89 dense inference with the frozen full-data BERT checkpoint."""
import numpy as np, torch, ce
from ce import gpu,log,load_model,save_model,F
from transformers import BertModel
from pathlib import Path
b=ce.out;s=b.parent/'39_joint_aspect/expand72/search78'
ce.utils.set_seed(42)
tok=np.load(b/'dense_tokens.npz');p,q=gpu(tok['p']),gpu(tok['q'])
def dense():
 net=BertModel.from_pretrained(b/'bert',local_files_only=True,add_pooling_layer=False,attn_implementation='sdpa').cuda()
 load_model(net,str(b/'bert_dense.safetensors'))
 def encode(t):
  m=t.ne(0)
  with torch.autocast('cuda',dtype=torch.bfloat16): h=net(t,attention_mask=m).last_hidden_state
  return F.normalize((h.float()*m.unsqueeze(-1)).sum(1),dim=1)
 path=Path('dense89.safetensors')
 load_model(net,str(path))
 with torch.inference_mode():
  net.eval()
  doc=torch.cat([encode(t) for t in p.split(192)])
  indices=[];scores=[]
  for t in q.split(192):
   v,i=(encode(t)@doc.T).topk(100)
   indices.append(i.cpu().numpy());scores.append(v.cpu().numpy())
  np.savez('dense89.npz',c=np.vstack(indices),s=np.vstack(scores))
 log('dense done')
if __name__=='__main__':dense()
