"""Exact parametric quantization plateau certificate for actual QGRD line-search.
All candidate packed tensors inspected; no assumption about float optimizer family.
"""
import qgrd_reference as Q
import numpy as np, math,time,json,hashlib
def prepare():
 raw=open('qgrd_train.bin','rb').read();a=sorted(set(raw));K=len(a)+int(len(a)<256);h=1
 while Q.wiresize(len(a),h+1)<=Q.CAP:h+=1
 p=Q.init(K,h);cp=Q.quant(p,a,h);x,y=Q.ids(raw,a);ii=np.random.default_rng(0).permutation(x.shape[1])[:16];x=x[:,ii];y=y[:,ii]
 old,g=Q.batch(Q.Net(cp),x,y,True);delta=[]
 for gg in g:
  z=gg/y.size;m=.1*z;v=.001*z*z;delta.append((.001*(m/(1-.9))/(np.sqrt(v/(1-.999))+1e-8)).astype(np.float32))
 out=[];k=0
 while True:
  alpha=np.float32(math.ldexp(1.,-k))
  q=[(u-alpha*d).astype(np.float32) for u,d in zip(p,delta)]
  if all(np.array_equal(u,z) for u,z in zip(p,q)):break
  c=Q.quant(q,a,h)
  if c==cp:break
  out.append((k,c,Q.unpack(c)[2]));k+=1
 return cp,x,y,old,out
def modes(A,B,k):
 # Actual integer arrays identical, exact exponent either fixed or +k.
 z=[]
 for (a,s),(b,t) in zip(A,B):
  if not np.array_equal(a,b):return None
  if not np.any(a):z.append(0)
  elif t==s:z.append(0)
  elif t==s+k:z.append(1)
  else:return None
 return tuple(z)
def groups(P):
 out=[];i=0
 while i<len(P):
  if i+1==len(P):out.append((i,i,None));break
  m=modes(P[i][2],P[i+1][2],P[i+1][0]-P[i][0])
  if m is None:out.append((i,i,None));i+=1;continue
  j=i+1
  while j+1<len(P) and modes(P[i][2],P[j+1][2],P[j+1][0]-P[i][0])==m:j+=1
  out.append((i,j,m));i=j+1
 return out
def trace(net,x,y):
 h=np.zeros((x.shape[1],net.h),np.int64);H=[];RH=[];U=[];R=[];N=[];NEXT=[];LG=[];score=Q.Score()
 for xt,yt in zip(x,y):
  H.append(h.copy());az=net.af[0].run(h,xt);ar=net.af[1].run(h,xt)
  u=Q.gate(az,net.af[0].S);r=Q.gate(ar,net.af[1].S)
  rh=Q.round_scale(r*h,Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH)
  n=Q.round_scale(net.af[2].run(rh,xt),net.af[2].S,Q.SH,-Q.QH,Q.QH)
  H2=Q.round_scale((Q.DG-u)*h+u*n,Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH)
  lg=Q.round_scale(net.out.run(H2),net.out.S,0);score.add(*Q.partition(lg,yt))
  RH.append(rh);U.append(u);R.append(r);N.append(n);NEXT.append(H2);LG.append(lg);h=H2
 def flat(a):return np.concatenate(a,axis=0)
 return score,tuple(map(flat,(H,RH,U,R,N,NEXT,LG)))
def same_consumer(net,x,T):
 # Not dynamic propagation; evaluates fixed rep trace consumers at one endpoint.
 # Every affine argument at a fixed rep trace is A+B*beta, so endpoint equality
 # for monotone rounded/clipped consumers proves equality on whole interval.
 h,rh,u,r,n,H,lg=T;xx=x.reshape(-1)
 if not np.array_equal(Q.gate(net.af[0].run(h,xx),net.af[0].S),u):return False
 if not np.array_equal(Q.gate(net.af[1].run(h,xx),net.af[1].S),r):return False
 if not np.array_equal(Q.round_scale(net.af[2].run(rh,xx),net.af[2].S,Q.SH,-Q.QH,Q.QH),n):return False
 if not np.array_equal(Q.round_scale(net.out.run(H),net.out.S,0),lg):return False
 return True
def run():
 t=time.perf_counter();base,x,y,old,P=prepare();prep=time.perf_counter()-t
 G=groups(P);print('actual packed candidates',len(P),'groups',[(P[i][0],P[j][0],m) for i,j,m in G],flush=True)
 reps=0;checks=0;skips=0;covered=[];accept=None;tt=0.;ct=0.
 for bi,bj,mode in G:
  i=bi
  while i<=bj:
   t=time.perf_counter();sc,T=trace(Q.Net(P[i][1]),x,y);tt+=time.perf_counter()-t;reps+=1
   sg=Q.cmp(sc,old);j=i
   if sg>=0:
    accept=P[i][0];covered.append((P[i][0],P[i][0],sg));break
   if mode is not None and i<bj:
    # Reverify exact family relation relative to current representative.
    assert all(modes(P[i][2],P[k][2],P[k][0]-P[i][0])==mode for k in range(i+1,bj+1))
    def ok(k):
     nonlocal checks,ct
     z=time.perf_counter();a=same_consumer(Q.Net(P[k][1]),x,T);ct+=time.perf_counter()-z;checks+=1;return a
    if ok(bj):j=bj
    else:
     lo=i;hi=bj
     # consumer equality set is interval containing beta=1, so false monotone.
     while hi-lo>1:
      m=(lo+hi)//2
      if ok(m):lo=m
      else:hi=m
     j=lo
   covered.append((P[i][0],P[j][0],sg));skips+=j-i
   print('plateau',covered[-1], 'reps',reps,'checks',checks,flush=True)
   i=j+1
  if accept is not None:break
 r={'packed_candidates':len(P),'groups':[(P[i][0],P[j][0],m) for i,j,m in G],'certified_intervals':covered,'accepted_k':accept,'representative_replays':reps,'endpoint_checks':checks,'skipped_replays':skips,'prepare_s':prep,'replay_s':tt,'certificate_s':ct}
 open('qgrd_plateau_result.json','w').write(json.dumps(r,indent=2));print(r,flush=True)
if __name__=='__main__':run()
