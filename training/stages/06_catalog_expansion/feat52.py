"""Exp52: ranking features for the category-expanded candidate pool."""
from pathlib import Path
import sys,numpy as np
d=Path(__file__).resolve().parent
b=d.parent/'36_bert_electra_only'
sys.path.insert(0,str(b))
dest40=d/'expand52'/sys.argv[1]
new40=np.load(dest40/'new.npz')
from pathlib import Path
import sys,re,numpy as np,math
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
out=b
sys.path.insert(0,str(out.parents[1]))
import utils
cat,t,test=utils.load_data(out.parents[1]/'data/project_release')
qs=t+test
data=np.load(out/'pool.npz')
rows=np.r_[data['va'],np.arange(len(t),len(qs))]
rows=new40['rows'];c=new40['c']
fit=data['fit']
def terms(x):return set(re.findall('[a-z0-9]{3,}',utils.clean_text(x)))-ENGLISH_STOP_WORDS
def norm(x):return ' '.join(re.findall('[a-z0-9]+',utils.clean_text(x)))
docs=[terms(utils.product_text(x)) for x in cat]
title=[terms(x['title']) for x in cat]
stores=[norm(x['store']) for x in cat]
df=Counter(w for doc in docs for w in doc)
idf={w:math.log(50001/(v+1)) for w,v in df.items()}
rare=np.zeros((*c.shape,6),np.float32)
attr=np.zeros((*c.shape,5),np.float32)
for i,row in enumerate(c):
    rev=[terms(a['text']) for a in qs[rows[i]]['reviews']]
    txt=' '+norm(utils.query_text(qs[rows[i]]))+' '
    cnt=Counter(w for s in rev for w in s)
    common=[set(cnt).intersection(docs[j]) for j in row]
    freq=Counter(w for a in common[:140] for w in a)
    weights={w:idf[w]*math.log(141/(1+max(1,freq[w]))) for w in cnt if w in idf}
    for k,a in enumerate(common):
        v=row[k];store=stores[v]
        attr[i,k]=[len(a&title[v])/max(1,len(title[v])),sum(bool(s&title[v]) for s in rev),txt.count(' '+store+' ') if len(store)>2 else 0,bool(cat[v]['description'].strip()),len(a)/max(1,len(docs[v]))]
        if not a:continue
        u=sorted(a)
        rare[i,k]=[sum(weights[w] for w in u),max(weights[w] for w in u),sum(weights[w] for w in u if w in title[v]),sum(weights[w]*(cnt[w]-1) for w in u),sum(df[w]<=100 for w in u),sum(any(w in s and freq[w]<=5 for w in u) for s in rev)]
    if i%1000==0:print(i,flush=True)
aux=[1/(60.+new40['rank'][:,:,0].astype(float)),np.log1p(np.bincount(data['c'][fit,:100].ravel(),minlength=len(cat))[c])]
for tag in ['bm','dense']:
    with np.load(out/(tag+'.npz')) as a:ids=a['c'][rows];sc=a['s'][rows]
    raw=np.zeros_like(c,dtype=np.float32);rr=raw.copy()
    for i,row in enumerate(c):
        mp={j:k for k,j in enumerate(ids[i])}
        pos=np.asarray([mp.get(j,200) for j in row])
        raw[i]=sc[i,np.minimum(pos,199)]
        rr[i]=np.where(pos==200,0,1/(pos+10))
    aux.extend([raw,rr,(rr>0).astype(np.float32)])
np.savez(dest40/'features.npz',rows=rows,c=c,rare=rare,attr=attr,ret=np.stack(aux,axis=-1).astype(np.float32))
print('done')

