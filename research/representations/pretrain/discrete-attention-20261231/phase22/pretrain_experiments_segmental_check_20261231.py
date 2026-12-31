"""Independent exact enumeration and prefix normalization for SGM1."""
import sys,collections,json
from fractions import Fraction as F
import numpy as np
import segmental as S
import latent as L
def exact_problem(cp,raw,full=False):
 base,n,lex,q=S.unpack(cp);E,R,M,P=map(L.exact_rows,q);B=S.base_table(base);P=P[0];T=[b'']+lex
 def byteprob(i):
  p=256 if i==0 else raw[i-1];h=1;v=1;x=raw[i]
  for k in range(7,-1,-1):
   y=(x>>k)&1;r=int(B[p,h-1]);v*=r if y else 256-r;h=2*h+y
  return F(v,1<<64)
 events=[[] for _ in raw];paths=[]
 for i in range(len(raw)):
  events[i].append((0,1,byteprob(i)))
  for t,x in enumerate(lex,1):
   rest=raw[i:];m=min(len(rest),len(x))
   if rest[:m]==x[:m]:events[i].append((t,len(x) if len(x)<=len(rest) else 0,F(1)))
 def visit(i,s,w,c):
  for t,l,p in events[i]:
   ww=w*E[s][t]*p;cc=c+[(0,s,t)]
   if not l or i+l==len(raw):paths.append((ww,cc));continue
   visit(i+l,s,ww*M[t][0],cc+[(2,t,0)])
   for j in range(n):visit(i+l,j,ww*M[t][1]*R[t][j],cc+[(2,t,1),(1,t,j)])
 for i,p in enumerate(P):visit(0,i,p,[(3,0,i)])
 z=sum((w for w,_ in paths),F(0));cnt=[np.zeros(r.shape,dtype=object) for r in q]
 for w,c in paths:
  for a,b,d in c:
   if a==3:cnt[a][d]+=w/z
   else:cnt[a][b,d]+=w/z
 return z,cnt,events
def check(lib):
 base=b'SBN1\0\0'+bytes([128])*255+bytes(8);rng=np.random.default_rng(12)
 cp=S.pack(base,2,[b'AA',b'AAA',b'AB'],[rng.integers(0,16,s,dtype=np.uint8) for s in S.shape(2,3)])
 raw=b'AA';z,cnt,events=exact_problem(cp,raw);off=[0];ts=[];ls=[];bn=[]
 for ev in events:
  bn.append(int(ev[0][2]*(1<<64)))
  for t,l,p in ev:ts.append(t);ls.append(l)
  off.append(len(ts))
 G=(np.array(off,np.int64),np.array(ts,np.uint16),np.array(ls,np.uint16));(sc,M),c,dc=S.run(cp,G,np.array(bn,np.uint64),lib,True,DOC=2)
 hat=F(2)**sc.S
 for n,k in sc.Z.items():hat*=F(n)**(-k)
 d=F((1<<64)-M,1<<64);assert d*hat<=z<=hat/d
 err=max(float(np.max(np.abs(a.astype(float)-b))) for a,b in zip(cnt,c));assert err<1e-12
 assert sum((exact_problem(cp,b'A'+bytes([i]))[0] for i in range(256)),F(0))==exact_problem(cp,b'A')[0]
 assert sum((exact_problem(cp,bytes([i]))[0] for i in range(256)),F(0))==1
 print(json.dumps(dict(type='CONTROL',exact_prefix_law=True,all_byte_normalization=512,exact_marginal_in_native_certificate=True,expected_counts_error=err,censored_paths=sum(l==0 for l in ls),complete_lexeme_paths=sum(t>0 and l>0 for t,l in zip(ts,ls)))),flush=True)
if __name__=='__main__':check(S.loadlib(sys.argv[1]))
