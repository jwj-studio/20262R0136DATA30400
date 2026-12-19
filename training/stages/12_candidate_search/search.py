"""Exp78-82: reverse similarity, per-review votes and item-graph propagation for new candidates."""
from vectors import *
torch.backends.cuda.matmul.allow_tf32=True
def fl(a):return torch.as_tensor(a,dtype=torch.float,device='cuda')
def vec(n):return F.normalize(fl(np.load(n+'.npy')),dim=-1)
D=vec(str(d/'review55/doc_vec'))
def graph():
 js=[];ws=[]
 for j in range(0,len(D),512):
  s=D[j:j+512]@D.T;s[:,j:j+len(s)].fill_diagonal_(-1)
  v,k=s.topk(24)
  js.append(k);ws.append((v*30).softmax(1))
 return torch.cat(js),torch.cat(ws)
G,W=graph()
def run(tag):
 proxy=tag.startswith('proxy');test=tag=='test'
 q=vec('proxyD' if proxy else 'docQ')
 centers=[]
 for j in range(0,len(D),512):
  s=D[j:j+512]@q[gpu(fit)].T
  rr=np.where((gold[fit]>=j)&(gold[fit]<j+len(s)))[0]
  s[gpu(gold[fit][rr]-j),gpu(rr)]=-1
  centers.append(s.topk(32).values)
 center=torch.cat(centers)
 q=q[20000:] if test else q[gpu(va)]
 rv=vec('testR' if test else 'proxyQ' if proxy else 'trainR')
 if not test:rv=rv[gpu(va)]
 idx=np.where(z['mask'][int(tag[-1])])[0] if proxy else np.arange(20000) if test else fit
 ref=vec('proxyR' if proxy else 'trainR')[gpu(idx)]
 known=np.zeros(50000);known[gold[idx]]=1
 single=vec(str(d/'review55'/('test_vec' if test else 'train_vec'))).reshape(-1,5,768)
 if not test:single=single[gpu(va)]
 if proxy:single=single[torch.arange(len(va))[:,None],gpu(z['o'][va,:3])]
 old=np.load(w/(tag+'pool.npz'))['c']
 if proxy:
  bm=np.load(u/'base68.npz')['c']
  base=utils.rrf([bm,np.load(u/'dense67.npz')['c']],[.5,.5],k=160,c=60)[0]
  br=np.load(u/'bmref.npy',mmap_mode='r')
 else:
  base=np.load(d/'expand52'/tag/'scored.npz')['c'][:,:160]
  bm=np.load(b/'bm.npz')['c'];bm=bm[20000:] if test else bm[va]
  br=np.load(tag+'bm.npz')['c']
 out=[];stats=[]
 for j in range(0,len(q),128):
  sl=slice(j,j+128);s=q[sl]@D.T;n=len(s)
  def zero():return torch.zeros_like(s)
  def rank(k):return zero().scatter_(1,k,30/(30+torch.arange(k.shape[1],device='cuda',dtype=s.dtype))[None].expand(n,-1))
  r=rv[sl]@ref.T
  r1=gpu(gold[idx])[r.topk(120).indices]
  r2=gpu(gold[idx[top(br[sl][:,idx],120)]]) if proxy else gpu(br[sl])
  rs=.65*rank(r1)+.35*rank(r2)
  rr=rs.topk(80).indices
  cs=s-.5*center.mean(1);cr=cs.topk(40).indices
  a=single[sl]@D.T
  vote=sum(rank(k) for k in a.topk(100).indices.unbind(1))/a.shape[1]
  indiv=vote.topk(40).indices
  doc=gpu(base[sl]);seed=rank(doc)+rs+vote+rank(cr)
  def diffuse(x):
   val,k=x.topk(160)
   return zero().scatter_add_(1,G[k].flatten(1),(val.unsqueeze(-1)*W[k]).flatten(1))
  g=diffuse(seed);g2=diffuse(g);gr=(g+.5*g2).topk(40).indices
  groups=[gpu(old[sl]),cr,rr,doc,indiv,gr]
  c=torch.cat(groups,1)
  # keep only first occurrence, leaving repeated slots masked
  first=torch.full_like(s,999,dtype=torch.long).scatter_reduce_(1,c,torch.arange(c.shape[1],device='cuda')[None].expand_as(c),reduce='amin')
  def get(x):return x.gather(1,c)
  ok=get(first)==torch.arange(c.shape[1],device='cuda')
  single_s=a.gather(2,c[:,None].expand(-1,a.shape[1],-1))
  reverse=(center[c]<get(s).unsqueeze(2)).float().mean(2)
  features=[get(x) for x in [rank(doc),rank(gpu(bm[sl])),s,cs,rank(s.topk(200).indices),rank(cr),vote,g,g2,rank(r1),rank(r2),rs,zero().scatter_(1,gpu(gold[idx])[None].expand(n,-1),r)]]
  features.extend([fl(known)[c],reverse,single_s.mean(1),single_s.amax(1),single_s.amin(1),single_s.std(1),get(s)-center[c][:,:,0]])
  if not test:
   hits=[(k==gpu(gold[va[sl]])[:,None]).any(1) for k in groups]
   stats.append(torch.stack([*hits,hits[2]|hits[3],ok.logical_and(c==gpu(gold[va[sl]])[:,None]).any(1)],1).cpu().numpy())
  out.append((c.int().cpu().numpy(),ok.cpu().numpy(),torch.stack(features,2).half().cpu().numpy()))
  if j%2560==0:ce.log(tag,j)
 c,ok,x=map(np.vstack,zip(*out))
 assert ok[:,:28].all() and np.isfinite(x).all()
 np.savez(tag+'82.npz',c=c,ok=ok,x=x)
 if stats:
  h=np.vstack(stats);np.save(tag+'hits.npy',h);print(tag,h.sum(0),h[~h[:,0]].sum(0))
 ce.log(tag,'done')
for tag in sys.argv[1:]:run(tag)
