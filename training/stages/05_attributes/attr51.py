"""Exp51: product attribute, brand and store match features for candidates."""
from pathlib import Path
import sys,re,unicodedata,math,json,time
import numpy as np
from collections import Counter,defaultdict
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
d=Path(__file__).resolve().parent;w=d/'attr51';w.mkdir(exist_ok=True)
b=d.parent/'36_bert_electra_only';root=d.parents[1]
sys.path.insert(0,str(root))
import utils
clock=time.monotonic()
def log(*a):print(round(time.monotonic()-clock),*a,flush=True)
cat,train,test=utils.load_data(root/'data/project_release')
p=np.load(b/'pool.npz');fit,va,gold=p['fit'],p['va'],p['gold']
assert not np.intersect1d(gold[fit],gold[va]).size
assert [cat[j]['item_id'] for j in gold]==[t['item_id'] for t in train]
# Only the hand-written unit and attribute vocabulary from Exp21, no saved scores.
units={}
for k,f,names in [('length',25.4,'inch inches in.'),('length',10,'cm centimeters'),('length',1,'mm'),('length',304.8,'feet ft foot'),('volume',1,'ml milliliters'),('volume',1000,'l liter liters litre litres'),('volume',946.35,'qt quart quarts qts'),('volume',3785.4,'gal gallon gallons'),('volume',29.574,'fl_oz'),('oz',1,'oz ounce ounces'),('weight',1,'g grams'),('weight',1000,'kg'),('weight',453.59,'lb lbs pound pounds'),('count',1,'pc pcs piece pieces count pack pk ct'),('watt',1,'w watts watt')]:
    for u in names.split():units[u]=(k,f)
measure=re.compile(r'(?<![\w./])(\d{1,5}(?:\.\d+)?)\s*[- ]?\s*('+'|'.join(map(re.escape,units))+r')(?!\w)')
pack=re.compile(r'\b(?:set|pack|box|case)\s+of\s+(\d{1,3})\b')
code=re.compile(r'\b(?=[a-z0-9-]{4,22}\b)[a-z]{1,8}-?\d{2,}[a-z0-9]*\b')
words={'color':'red blue green yellow white black gray purple pink teal beige orange brown navy turquoise silver gold clear ivory','material':'glass ceramic porcelain silicone plastic wood bamboo metal cotton polyester acrylic stainless aluminum copper cast_iron stoneware leather microfiber rubber','size':'king queen twin full California_king','shape':'round square rectangular oval'}
words.update({'power':'electric manual cordless rechargeable battery solar','finish':'matte glossy brushed polished satin','mount':'freestanding countertop wall_mounted','fabric':'velvet linen silk wool flannel satin','feature':'nonstick dishwasher_safe microwave_safe waterproof washable insulated stackable foldable removable adjustable magnetic'})
lookup={v:k for k,l in words.items() for v in l.lower().split()}
lookup['satin']='finish'
attrword=re.compile(r'\b(?:'+'|'.join(map(re.escape,lookup))+r')\b')
neg=re.compile(r"\b(?:not|never|without|isnt|isn['’]t|wasn['’]t|no|unlike|instead of|rather than|wanted|wish|expected|old|previous|compared to|thought)\b(?:\s+[\w'’]+){0,3}\s*$")
def norm(s):
 s=unicodedata.normalize('NFKC',utils.clean_text(s)).replace('grey','gray').replace('wooden','wood')
 s=re.sub(r'\b(?:fluid|fl\.?)\s*(?:ounces?|oz)\b','fl_oz',s)
 s=re.sub(r'(?<=\d)["″]',' inch ',s)
 for a,bv in [('cast iron','cast_iron'),('california king','california_king'),('non-stick','nonstick'),('non stick','nonstick'),('wall mounted','wall_mounted'),('dishwasher safe','dishwasher_safe'),('microwave safe','microwave_safe')]:s=s.replace(a,bv)
 return s
def parse(s,review=False):
 yes=defaultdict(set);no=defaultdict(set)
 def put(k,x,pos):
  reject=review and neg.search(s[max(0,pos-48):pos])
  (no if reject else yes)[k].add(x)
 for m in measure.finditer(s):
  n,u=m.groups();k,f=units[u]
  if float(n)>0:put(k,round(float(n)*f,2),m.start())
 for m in pack.finditer(s):put('count',int(m[1]),m.start())
 for m in attrword.finditer(s):put(lookup[m[0]],m[0],m.start())
 for m in code.finditer(s):put('model',m[0].replace('-',''),m.start())
 return dict(yes),dict(no)
def match(k,x,y):
 if x&y:return True
 return k in ('length','weight','volume','oz') and any(abs(i-j)<=.03*max(i,j) for i in x for j in y)
def terms(s):
 a=re.findall('[a-z0-9_]+',s)
 good=[len(t)>=3 and t not in ENGLISH_STOP_WORDS for t in a]
 uni={t for i,t in enumerate(a) if good[i]}
 bi={a[i]+' '+a[i+1] for i in range(len(a)-1) if good[i] and good[i+1]}
 return uni,bi
def prepare():
 df=Counter();docs=[]
 for i,v in enumerate(cat):
  a=norm(v['title']);b=norm(v['features']+' '+v['description'])
  u,x=terms(a);t,y=terms(b)
  un=u|t;bi=x|y
  df.update(un);df.update(bi)
  docs.append((parse(a)[0],parse(b)[0],un,bi,u,x))
  if i%10000==0:log('catalog',i)
 log('catalog done',len(df))
 return docs,{t:math.log((1+len(cat))/(1+n)) for t,n in df.items()}
def query(item):
 reviews=[];freq=Counter();phrases=Counter();attrs=Counter()
 for r in item['reviews']:
  s=norm(r['text']);u,bi=terms(s);a,z=parse(s,True)
  freq.update(u);phrases.update(bi)
  attrs.update((k,v) for k,vals in a.items() for v in vals)
  reviews.append((a,z,u,bi))
 return reviews,freq,phrases,attrs,set(freq),set(phrases)
def row(q,doc,idf):
 rev,freq,phrases,attrs,words,bigs=q;title,body,du,db,tu,tb=doc
 a=[0]*28;got=set();miss=set()
 for i,(yes,no,uni,bi) in enumerate(rev):
  for k,x in yes.items():
   y=title.get(k) or body.get(k)
   if not y:continue
   j=0 if k in ('length','weight','volume','oz','watt','count') else 1 if k=='model' else 2 if k=='color' else 3 if k in ('material','fabric') else 4 if k in ('size','shape') else 5
   if match(k,x,y):
    a[j*3]+=1;a[18]+=int(k in title);got.add(i)
    a[19]+=int(any(attrs[k,v]>=2 for v in x&y))
   elif len(x)==len(y)==1 and k!='feature':
    a[j*3+1]+=1;a[20]+=int(k in title);miss.add(i)
  for k,x in no.items():
   y=title.get(k) or body.get(k)
   if y and match(k,x,y):
    a[21]+=1;a[22]+=int(k in title)
    a[3*(0 if k in ('length','weight','volume','oz','watt','count') else 1 if k=='model' else 2 if k=='color' else 3 if k in ('material','fabric') else 4 if k in ('size','shape') else 5)+2]+=1
 a[23:]=[len(got),len(miss-got),len(miss&got),sum(a[0:18:3]),sum(a[1:18:3])]
 common=words&du;pair=bigs&db
 lx=[]
 for hits,ti,fr in [(common,tu,freq),(pair,tb,phrases)]:
  z=sorted(hits)
  lx.extend([len(z),max((idf[t] for t in z),default=0),sum(idf[t]**2 for t in z),sum(idf[t] for t in z if t in ti),sum(idf[t]*(fr[t]-1) for t in z),max((fr[t] for t in z),default=0)])
 lx.extend([sum(bool(uni&common) for _,_,uni,_ in rev),sum(bool(bi&pair) for _,_,_,bi in rev),len(common&tu)/max(len(tu),1)])
 return a+lx
def generate(part,docs,idf):
 path=w/(part+'.npz')
 if path.exists():return
 if part=='fit':
  rows=fit;mix=np.load(d/'category43/train_neg.npz')['mix']
  c=np.stack([list(dict.fromkeys([g,*z,*x[:30]]))[:21] for z,x,g in zip(mix,p['c'][fit],gold[fit])])
  assert (c[:,0]==gold[fit]).all()
 else:
  z=np.load(d/part/'new.npz');rows,c=z['rows'],z['c']
  assert np.array_equal(rows,va if part=='val' else np.arange(len(train),len(train)+len(test)))
 assert (np.diff(np.sort(c,axis=1),axis=1)>0).all()
 X=np.empty((*c.shape,43),np.float32);qs=train+test
 for i,r in enumerate(rows):
  q=query(qs[r])
  X[i]=[row(q,docs[k],idf) for k in c[i]]
  if i%1000==0:log(part,i)
 assert np.isfinite(X).all()
 tmp=path.with_suffix('.tmp.npz');np.savez(tmp,rows=rows,c=c,X=X);tmp.replace(path);log(part,'done',X.shape)
if __name__=='__main__':
 docs,idf=prepare()
 for part in sys.argv[1:]:generate(part,docs,idf)

