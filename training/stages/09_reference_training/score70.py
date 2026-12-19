"""Exp70: score review pairs with the ELECTRA review cross-encoder."""
from ce70 import *
from pool69 import pair_rank
def predict(tag,net,q,r,rows,items,k):
 path=Path(tag+'.npz')
 if path.exists():
  f=np.load(path)
  assert np.array_equal(rows,f['rows']) and np.array_equal(items,f['items'])
  return f['scores']
 outs=[]
 for j in range(0,len(rows),24000):
  dest=Path(f'{tag}_{j}.npz')
  a=rows[j:j+24000];h=items[j:j+24000]
  if dest.exists():
   f=np.load(dest);assert np.array_equal(a,f['rows']) and np.array_equal(h,f['items'])
   outs.append(f['scores'])
  else:
   v=infer(net,q,r,va[a],h,k)
   outs.append(v)
   np.savez('temp70.npz',rows=a,items=h,scores=v)
   Path('temp70.npz').replace(dest)
  ce.log(tag,j+len(a),len(rows))
 scores=np.concatenate(outs)
 np.savez(path,rows=rows,items=items,scores=scores)
 return scores
if __name__=='__main__':
 f=np.load('pool69.npz')
 net=net0()
 ce.load_model(net,'review70_1.safetensors')
 q=trim(z['q'],63,300);r=trim(z['r'],62,205)
 rr=f['rr_rows'];ri=f['ri']
 sc=predict('reference70',net,q,r,rr,ri,320)
 a=np.full((len(va),len(gold)),np.nan,np.float32)
 a[rr,ri]=sc
 warm,cold=pair_rank(f['rr'][:,:,:40])
 assert np.isfinite(take(a,warm)).all()
 j=take(warm,(-take(a,warm)).argsort(1))
 ce.log('reference top40 warm',*[float((arr[:,:10]==va[:,None]).any(1).mean()) for arr in (warm,j)])
 del a
 ce.load_model(net,str(b/'electra_ce.safetensors'))
 dr=f['dr'];di=f['di']
 sc=predict('document70',net,gpu(z['q']),gpu(np.load(b/'products.npy')),dr,di,512)
 a=np.full((len(va),50000),np.nan,np.float32)
 a[dr,di]=sc
 base=f['base']
 j=take(base,(-take(a,base)).argsort(1))
 ce.log('doc top80 baseline',float((j[:,:10]==gold[va,None]).any(1).mean()))
 ce.log('done')
