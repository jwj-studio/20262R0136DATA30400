"""Exp82: merge 28 existing and 12 new candidates into the 40-candidate shortlist."""
from vectors import *
import os
home=Path.cwd()
os.chdir(u)
from ce70 import infer,net0,trim
os.chdir(home)
tags=['proxy0','proxy1','val','test']
def prep(tag):
 proxy=tag.startswith('proxy')
 f=np.load(tag+'82.npz');x=f['x'].astype('f');ok=f['ok'];c=f['c']
 if proxy:
  src=np.load(u/'matched.npy');el=np.load(u/'matched_el.npy')
 else:
  src=np.load(d/'expand52'/tag/'scored.npz')['c'][:,:160]
  batches=[]
  for j in range(0,len(src),100):
   y=[]
   for folder,start,left,right in [(b,j+2000 if tag=='test' else j,0,100),(d/tag,j,100,140),(d/'expand52'/tag,j,140,160)]:
    h=np.load(folder/f'scores/electra{start}.npz')
    assert np.array_equal(h['c'][:,:right-left],src[j:j+100,left:right])
    y.append(h['y'][:,:right-left,0])
   batches.append(np.hstack(y))
  el=np.vstack(batches)
 es=np.full(c.shape,np.nan,'f')
 for j in range(0,len(c),128):
  a=slice(j,j+128);mat=np.full((len(src[a]),50000),np.nan,'f')
  np.put_along_axis(mat,src[a],el[a],1);es[a]=take(mat,c[a])
 es[:,:28]=np.load(w/(tag+('el.npy' if proxy else 'alldoc.npy')))
 assert np.isfinite(es[:,:28]).all()
 def rank(v):return np.where(ok,v,-999).argsort(1)[:,::-1].argsort(1)
 a=np.nan_to_num(es,nan=-100.)
 score=1/(6+rank(a))+.6/(6+rank(x[:,:,3]))+.45/(6+rank(x[:,:,6]))+.25/(6+rank(x[:,:,7]))+.4/(6+rank(x[:,:,1]))
 extra=ok.copy();extra[:,:28]=False
 def choose(s,k):
  ix=top(np.where(extra,s,-999),k)
  assert take(extra,ix).all()
  np.put_along_axis(extra,ix,False,1)
  return ix
 ix=np.column_stack([np.broadcast_to(np.arange(28),(len(c),28)),choose(x[:,:,11],4),choose(score+.12*x[:,:,11],6),choose(a,2)])
 cc=take(c,ix);xx=take(x,ix[:,:,None]);ee=take(es,ix)
 inv=np.full(50000,-1);inv[gold]=np.arange(len(gold))
 rid=np.where(xx[:,:,13]>0,inv[cc],-1)
 assert (np.diff(np.sort(cc,axis=1),axis=1)>0).all()
 assert np.array_equal(rid[:,:28],np.load(w/(tag+'pool.npz'))['rid'])
 if tag=='val':assert not np.isin(rid,va).any()
 re=np.full(cc.shape,np.nan,'f');re[:,5:28]=np.load(w/(tag+'ref.npy'))[:,5:28]
 np.savez(tag+'short.npz',c=cc,x=xx,rid=rid,el=ee,ref=re)
 ce.log(tag,'new doc',np.isnan(ee).sum(),'review',((rid>=0)&np.isnan(re)).sum())
def run(net,tag,kind):
 path=Path(tag+kind+'.npy')
 if path.exists():return
 f=np.load(tag+'short.npz');proxy=tag.startswith('proxy');test=tag=='test'
 s=f[kind];ids=f['c'] if kind=='el' else f['rid']
 if kind=='el':
  q=gpu(z['q'][va] if proxy else np.load(b/'test_q.npy') if test else np.load(b/'train_q.npy')[va]);r=gpu(np.load(b/'products.npy'));k=512
 else:
  q=trim(z['q'][va],63,300) if proxy else gpu(np.load(w/'test72q.npy') if test else np.load(w/'train72q.npy')[va])
  r=trim(z['r'],62,205) if proxy else gpu(np.load(w/'ref72.npy'));k=320
 rows,col=np.where((ids>=0)&np.isnan(s))
 for j in range(0,len(rows),16000):
  rr=rows[j:j+16000];ii=col[j:j+16000]
  dest=Path(tag+kind+str(j)+'.npy')
  if not dest.exists():np.save(dest,infer(net,q,r,rr,ids[rr,ii],k))
  s[rr,ii]=np.load(dest);ce.log(tag,kind,j+len(rr),len(rows))
 assert np.array_equal(np.isfinite(s),ids>=0)
 np.save(path,s)
if __name__=='__main__':
 for t in tags:
  if not Path(t+'short.npz').exists():prep(t)
 for group in [tags[:3],tags[3:]]:
  net=net0()
  for t in group:run(net,t,'el')
  ce.load_model(net,str(u/'review70_1.safetensors'))
  for t in group:run(net,t,'ref')
 ce.log('complete')
