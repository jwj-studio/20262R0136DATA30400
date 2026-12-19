"""Exp36: tokenize products and review queries for the cross-encoders."""
from prep import *
tok=AutoTokenizer.from_pretrained(out/'bert',local_files_only=True)
assert tok.pad_token_id==0 and tok.cls_token_id==101 and tok.sep_token_id==102
def encode(xs,k):
    return np.concatenate([tok(xs[i:i+512],max_length=k,truncation=True,padding='max_length',add_special_tokens=False,return_tensors='np')['input_ids'].astype(np.int32) for i in range(0,len(xs),512)])
P=encode(prod_texts,205)
np.save(out/'products.npy',P)
print('products',P.shape,flush=True)
for tag,qs in [('train',train),('test',test)]:
    rows=[]
    for i in range(0,len(qs),500):
        rows.append(encode([build_salience_query_ce(x) for x in qs[i:i+500]],300))
        if i%5000==0:print(tag,i,flush=True)
    np.save(out/(tag+'_q.npy'),np.vstack(rows))
print('done')
