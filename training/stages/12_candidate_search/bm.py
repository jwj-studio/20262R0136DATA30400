"""Exp78: BM25 scores reused by the extended candidate search."""
from settings import *
from retrieve72 import model
cat,t,test=utils.load_data(root/'data/project_release')
for tag,ix,qs in [('val',fit,[t[j] for j in va]),('test',np.arange(len(t)),test)]:
 ref=[t[j] for j in ix]
 m=model([dict(store='',title='',features='',description=utils.query_text(o)) for o in ref],ref)
 c,s=m.search_instances(qs,top_k=120,idf_power=.75,chunk=128)
 np.savez(tag+'bm.npz',c=gold[ix[c]],s=s)
 print(tag,c.shape)
