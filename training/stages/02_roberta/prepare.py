"""Exp37: prepare RoBERTa token inputs from the Exp36 pool."""
from pathlib import Path
import sys,os,numpy as np,hashlib,json
os.environ['HF_HUB_OFFLINE']='1'
out=Path(__file__).resolve().parent
src=out.parent/'36_bert_electra_only'
sys.path.insert(0,str(src))
from prep import train,test,catalog,prod_texts,build_salience_query_ce,AutoTokenizer,utils
tok=AutoTokenizer.from_pretrained(out/'base',local_files_only=True)
assert (tok.bos_token_id,tok.eos_token_id,tok.pad_token_id)==(0,2,1)
data=np.load(src/'pool.npz')
ids={x['item_id']:i for i,x in enumerate(catalog)}
assert np.array_equal(data['gold'],[ids[q['item_id']] for q in train])
for k in ('fit','val'):
    assert np.array_equal(data['va' if k=='val' else k],utils.make_splits(len(train),n_val=2000,seed=42)[k])
def encode(a,k):
    return np.concatenate([tok(a[i:i+512],add_special_tokens=False,truncation=True,padding='max_length',max_length=k,return_tensors='np')['input_ids'].astype(np.int32) for i in range(0,len(a),512)])
p=encode(prod_texts,180)
print('products',p.shape,flush=True)
q=encode([build_salience_query_ce(x,215) for x in train+test],260)
print('queries',q.shape,flush=True)
assert q.shape==(39858,260) and p.shape==(50000,180)
np.savez(out/'inputs.npz',q=q,p=p)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
paths=[src/x for x in ['pool.npz','bert_groups_0.npy','bert_groups_1.npy','features.npz','prep.py','sources.json']]+[out/'inputs.npz']+[x for x in (out/'base').iterdir() if x.name!='model.safetensors']
(out/'inputs.json').write_text(json.dumps({str(x.relative_to(out.parent)):digest(x) for x in paths},indent=2))
print('done')
