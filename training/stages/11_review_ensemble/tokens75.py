"""Exp75: tokenize review sets for the RoBERTa review-pair model."""
from settings import *
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(b.parent/'37_roberta/base',local_files_only=True)
cat,t,test=utils.load_data(root/'data/project_release')
for key,items in [('train',t),('test',test)]:
 assert all(len(q['reviews'])==5 for q in items)
 out=[]
 for j in range(0,len(items),300):
  a=tok([utils.clean_text(v['text']) for q in items[j:j+300] for v in q['reviews']],add_special_tokens=False,truncation=True,max_length=63,padding='max_length',return_tensors='np')['input_ids']
  out.append(a.astype(np.int32))
 np.save(key+'75ids.npy',np.vstack(out).reshape(len(items),5,63))
 print(key,len(items),flush=True)
