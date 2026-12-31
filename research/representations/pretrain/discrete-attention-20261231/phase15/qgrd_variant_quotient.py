"""Exact multi-version dot representation for actual quantized recurrent models.
No retraining, no heldout. Adapt by actual equal-state groups and sparse W differences.
"""
import numpy as np,sys,time,math,hashlib,json
import qgrd_reference as Q
from collections import defaultdict,Counter
class SharedDot:
 def __init__(self,Ws):
  self.W=[np.asarray(w,dtype=np.int64) for w in Ws];self.W0=self.W[0]
  self.d=[[(int(i),int(j),int((w-self.W0)[i,j])) for i,j in np.argwhere(w!=self.W0)] for w in self.W]
  self.cost=self.W0.size
  self.safe=self.W0.shape[0]*Q.QH*max(max(abs(int(x)) for x in w.flat) for w in self.W)<=1<<24
 def dot(self,H,metrics,share):
  V,B,D=H.shape;W=self.W;O=W[0].shape[1];C=self.cost
  U,iv=np.unique(H.reshape(-1,D),axis=0,return_inverse=True);iv=iv.reshape(V,B)
  vs=[set(int(x) for x in iv[v]) for v in range(V)];groups=[[] for _ in U]
  for v,S in enumerate(vs):
   for i in S:groups[i].append(v)
  shared=[];shared_v=[[] for _ in range(V)];direct_v=[[] for _ in range(V)]
  for i,G in enumerate(groups):
   eligible=[v for v in G if len(self.d[v])<C]
   # Exact min multiplication count for a single common reference basis:
   # choose shared if aggregate avoidable work exceeds one basis dot.
   use=share and sum(C-len(self.d[v]) for v in eligible)>C
   if use:
    shared.append(i)
    for v in G:(shared_v if v in eligible else direct_v)[v].append(i)
   else:
    for v in G:direct_v[v].append(i)
  metrics['raw_full_madd']+=V*B*C
  metrics['unique_pair_direct_madd']+=sum(map(len,vs))*C
  metrics['chosen_shared_madd']+=len(shared)*C+sum(len(g)*C for g in direct_v)+sum(len(g)*len(self.d[v]) for v,g in enumerate(shared_v))
  metrics['state_groups']+=len(U);metrics['state_rows']+=V*B;metrics['shared_groups']+=len(shared)
  def mul(h,w):
   if self.safe:return (h.astype(np.float32)@w.astype(np.float32)).astype(np.int64)
   return h@w
  values=np.empty((V,len(U),O),dtype=np.int64);base=np.empty((len(U),O),dtype=np.int64)
  if shared:base[shared]=mul(U[shared],self.W0)
  for v in range(V):
   G=shared_v[v]
   if G:
    A=U[G];z=base[G].copy()
    for i,j,d in self.d[v]:z[:,j]+=A[:,i]*d
    values[v,G]=z
   G=direct_v[v]
   if G:values[v,G]=mul(U[G],W[v])
  return np.stack([values[v,iv[v]] for v in range(V)])
def scale_aff(raw,af,x):
 z=raw.astype(object) if af.ob else raw
 y=z*af.mw+af.bs
 return y+(af.es[x] if af.es is not None else 0)
def all_step(nets,H,x,engines,metrics,share):
 # actual same causal order as Q.Net.step, different dot representation only
 V=len(nets);az=engines[0].dot(H,metrics,share);ar=engines[1].dot(H,metrics,share)
 uz=[];rz=[];rh=[]
 for v,n in enumerate(nets):
  u=Q.gate(scale_aff(az[v],n.af[0],x),n.af[0].S)
  r=Q.gate(scale_aff(ar[v],n.af[1],x),n.af[1].S)
  uz.append(u);rz.append(r)
  rh.append(Q.round_scale(r*H[v],Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH))
 rh=np.stack(rh);an=engines[2].dot(rh,metrics,share);nH=[]
 for v,n in enumerate(nets):
  z=Q.round_scale(scale_aff(an[v],n.af[2],x),n.af[2].S,Q.SH,-Q.QH,Q.QH)
  nH.append(Q.round_scale((Q.DG-uz[v])*H[v]+uz[v]*z,Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH))
 H=np.stack(nH);oo=engines[3].dot(H,metrics,share);lg=[]
 for v,n in enumerate(nets):
  lg.append(Q.round_scale(scale_aff(oo[v],n.out,None),n.out.S,0))
 return H,np.stack(lg)
def direct(nets,x,y):
 St=[];L=[];score=[Q.Score() for _ in nets];H=[np.zeros((x.shape[1],n.h),np.int64) for n in nets]
 t=time.perf_counter()
 for xt,yt in zip(x,y):
  ll=[]
  for v,n in enumerate(nets):
   H[v],lg,_=n.step(H[v],xt,False);ll.append(lg);score[v].add(*Q.partition(lg,yt))
  St.append(np.stack(H));L.append(np.stack(ll))
 sec=time.perf_counter()-t
 return score,St,L,sec
def shared(nets,x,y,ref,share):
 t=time.perf_counter();E=[SharedDot([n.q[j][0] for n in nets]) for j in (3,4,5,9)]
 H=np.zeros((len(nets),x.shape[1],nets[0].h),np.int64);M=Counter();scores=[Q.Score() for _ in nets]
 sec_setup=time.perf_counter()-t;compute=verify=0.
 for i,(xt,yt) in enumerate(zip(x,y)):
  t=time.perf_counter();H,L=all_step(nets,H,xt,E,M,share)
  for v in range(len(nets)):scores[v].add(*Q.partition(L[v],yt))
  compute+=time.perf_counter()-t;t=time.perf_counter()
  assert np.array_equal(H,ref[1][i]) and np.array_equal(L,ref[2][i]),i
  verify+=time.perf_counter()-t
 assert all(Q.cmp(a,b)==0 for a,b in zip(scores,ref[0]))
 return {'setup_s':sec_setup,'compute_s':compute,'verify_s':verify,'total_s':sec_setup+compute,'counts':dict(M),
 'matrix_nonzero_diffs':[list(map(len,e.d)) for e in E]}
def actual():
 raw=open('qgrd_train.bin','rb').read();a=sorted(set(raw));K=len(a)+int(len(a)<256);h=1
 while Q.wiresize(len(a),h+1)<=Q.CAP:h+=1
 p=Q.init(K,h);cp=Q.quant(p,a,h);x,y=Q.ids(raw,a)
 ii=np.random.default_rng(0).permutation(x.shape[1])[:Q.BDOC];x=x[:,ii];y=y[:,ii]
 old,g=Q.batch(Q.Net(cp),x,y,True);delta=[]
 for gg in g:
  z=gg/y.size;m=.1*z;v=.001*z*z;delta.append((.001*(m/(1-.9))/(np.sqrt(v/(1-.999))+1e-8)).astype(np.float32))
 variants=[cp];alphas=[];alpha=1.
 # Reproduce actual first-batch line-search prefix, no refit and no DEV.
 while True:
  q=[(u-np.float32(alpha)*d).astype(np.float32) for u,d in zip(p,delta)]
  c=Q.quant(q,a,h)
  if c==cp:break
  sc,_=Q.batch(Q.Net(c),x,y)
  variants.append(c);alphas.append((alpha,Q.cmp(sc,old)))
  if Q.cmp(sc,old)>=0:break
  alpha*=.5
 # Exact single recurrent-coordinate candidate set chosen by actual gradient
 # max magnitude across all learned recurrent W, all legal ticket values.
 idx=max((float(np.max(np.abs(g[j]))),j) for j in (3,4,5))[1]
 ij=np.unravel_index(np.argmax(np.abs(g[idx])),g[idx].shape);aa,hh,qq=Q.unpack(cp)
 val=int(qq[idx][0][ij]);single=[cp]
 for w in range(-7,8):
  if w==val:continue
  z=[(u.copy(),s) for u,s in qq];z[idx][0][ij]=w
  single.append(Q.pack(aa,hh,z))
 result={'source_train_sha':hashlib.sha256(raw).hexdigest(),'h':h,'batch_docs':list(map(int,ii)),
 'line_alphas':alphas,'selected_recurrent_tensor':idx,'selected_coord':list(map(int,ij)),'incumbent':val,'runs':{}}
 for kind,cs in [('actual_line_search_prefix',variants),('one_data_selected_all_legal_tickets',single)]:
  nets=[Q.Net(c) for c in cs];ref=direct(nets,x,y)
  z={'models':len(cs),'direct_seconds':ref[3],'direct_losses':[s.bits() for s in ref[0]],'grouped_direct':shared(nets,x,y,ref,False),'shared_basis':shared(nets,x,y,ref,True)}
  result['runs'][kind]=z;print(kind,z,flush=True)
 open('qgrd_variant_result.json','w').write(json.dumps(result,indent=2));print('PASS')
if __name__=='__main__':actual()
