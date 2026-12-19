"""Exp52: cross-encoder input views for the expanded pool."""
from pathlib import Path
import sys,numpy as np
d=Path(__file__).resolve().parent
b=d.parent/'36_bert_electra_only'
sys.path.insert(0,str(b))
dest40=d/'expand52'/sys.argv[1]
new40=np.load(dest40/'new.npz')
from prep import *
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import prep
tok=AutoTokenizer.from_pretrained(out/'bert',local_files_only=True)
def terms(x):
    return {w for w in re.findall('[a-z0-9]{3,}',x.lower()) if w not in ENGLISH_STOP_WORDS and cat_idf.get(w,0)>=3}
def enc(x,k):return tok(x,add_special_tokens=False,truncation=True,max_length=k)['input_ids']
P=np.load(out/'products.npy')
Q=np.vstack([np.load(out/'train_q.npy'),np.load(out/'test_q.npy')])
pool=np.load(out/'pool.npz')
evalrows=np.r_[pool['va'],np.arange(len(train),len(train)+len(test))]
allq=train+test
T=[];tail=[]
for a in range(0,len(prod_texts),1000):
    texts=prod_texts[a:a+1000]
    b=tok(texts,add_special_tokens=False,max_length=205,truncation=True,return_offsets_mapping=True)
    for x,off in zip(texts,b['offset_mapping']):
        vis=terms(x[:off[-1][1]]) if off else set()
        T.append(vis);tail.append(terms(x)-vis if len(off)==205 else set())
def packed(rows,n):
    a=np.zeros((len(rows),n),np.uint16)
    for j,row in enumerate(rows):a[j,:len(row)]=row
    return a
def vals(a):return a[:np.count_nonzero(a)].tolist()
def score(words):return sum(cat_idf[w]**2 for w in sorted(words))
evalrows=new40['rows']
dest=dest40/'views';dest.mkdir(exist_ok=True)
for start in range(0,len(evalrows),100):
    rows=evalrows[start:start+100]
    path=dest/f'{start}.npz'
    if path.exists():continue
    c=new40['c'][start:start+100,140:]
    qi=[];bi=[];bq=[];bp=[];qq=[]
    for j,i in enumerate(rows):
        q0=vals(Q[i]);seen=terms(tok.decode(q0))
        snippets=[]
        for r in allq[i]['reviews']:
            for sent in prep._SENT_SPLIT.split(clean_ce_text(r['text'])):
                words=sent.split()
                for u in range(0,len(words),28):
                    txt=' '.join(words[u:u+28]);a=terms(txt)
                    if a:snippets.append((txt,a))
        if not snippets:continue
        toks=enc([s+' | ' for s,_ in snippets],64)
        allw=set.union(*(a for _,a in snippets))
        missing=[a-seen for _,a in snippets]
        for col,v in enumerate(c[j]):
            ix=j*60+col
            if (allw-seen)&T[v]:
                best=max(range(len(snippets)),key=lambda h:score(missing[h]&T[v]))
                qq.append((toks[best]+q0)[:300]);qi.append(ix)
            matches=tail[v]&allw
            if not matches:continue
            key=max(sorted(matches),key=lambda w:cat_idf[w])
            m=re.search(r'(?<![a-z0-9])'+key+r'(?![a-z0-9])',prod_texts[v].lower())
            if not m:continue
            text=prod_texts[v]
            region=text[:m.start()].split()[-10:]+text[m.start():].split()[:18]
            pro=enc(' | '+' '.join(region)+' | ',64)
            if key not in terms(tok.decode(pro)):continue
            pv=(vals(P[v])[:72]+pro+vals(P[v])[72:])[:205]
            tv=terms(tok.decode(pv))
            opts=[h for h,(_,a) in enumerate(snippets) if key in seen or key in a]
            h=max(opts,key=lambda k:score(missing[k]&tv))
            qv=(toks[h]+q0)[:300] if missing[h]&tv else q0
            if key not in terms(tok.decode(qv)):continue
            bi.append(ix);bq.append(qv);bp.append(pv)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,rows=rows,c=c,qi=np.asarray(qi,np.int32),bi=np.asarray(bi,np.int32),qq=packed(qq,300),bq=packed(bq,300),bp=packed(bp,205))
    tmp.replace(path)
    print(round(time.time()-t0),start,len(qi),len(bi),flush=True)
print('complete')
