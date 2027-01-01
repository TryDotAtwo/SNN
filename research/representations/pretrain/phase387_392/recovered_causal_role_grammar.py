"""Proper causal role-conditioned donor inside the actual GRA1 latent
all-path decoder. Typed capture launch uses only completed delimiter
blocks of already emitted raw prefix, independent of latent parse.
New counts updated after observable cuts; old global grammar unchanged.
Source-only descriptor selects actual role pair; no answer or TEST.
Byte tokenizer causal cut route; generic other tokenizer deferred.
"""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from decimal import Decimal as D,localcontext,ROUND_FLOOR,ROUND_CEILING
from recovered_source_base import fields,descriptor,u
from phase170_ppm_reserve_grammar import prefix_inv,ratio,Grammar,Adaptive,get,blob
from big_factor_log_intervals import bounded
from causal_native_package import Reader,finish
import json,struct,sys,time,resource

class Bank:
 def __init__(self,G,ri,ro,mode):
  assert not G.tok.merges;self.G=G;self.ri=ri;self.ro=ro;self.mode=mode;self.H={};self.global_last={};self.C=defaultdict(Counter);self.N=Counter();self.direct=Counter();self.direct_n=0;self.uses=Counter()
 def frame(self):self.H={}
 def context(self):return (self.H if self.mode==0 else self.global_last).get(self.ri)
 def complete(self,body):
  i,V=self.G.parse(body);x=self.context()
  for k,v in enumerate(V):
   if (i,k)==self.ro:
    self.direct[v]+=1;self.direct_n+=1;self.uses['role_writes']+=1
    if x is not None:self.C[x][v]+=1;self.N[x]+=1;self.uses['conditional_writes']+=1
  for k,v in enumerate(V):self.H[i,k]=v;self.global_last[i,k]=v
 def prepare(self,w,j):
  # Each byte delimiter is known only after emitted. At position p
  # following a delimiter the previous raw block is completely prior.
  ds={self.G.tok.words[x][0]for x in (self.G.source_delims if j==0 else self.G.query_delims)};assert all(len(self.G.tok.words[x])==1 for x in (self.G.source_delims if j==0 else self.G.query_delims));n=len(w);O=[[],[]];start=0
  for end in (*[i for i,y in enumerate(w)if y in ds],n):
   x=self.context();C=self.C.get(x,Counter());T=self.N[x] if x is not None else 0
   for k,(H,N) in enumerate(((self.direct,self.direct_n),(C,T))):
    # Actual matched copy atoms, exact positive counts; full N includes
    # all unmatched donors, even when not present in target.
    for p in range(start,end+1):
     A=tuple((p+len(v),c)for v,c in H.items() if w.startswith(v,p));O[k].append((N,A))
   self.complete(w[start:end]);start=end+1
  assert len(O[0])==len(O[1])==n+1;return O

def extended(M,w,j,A,PL,PU,prec,lower,ro,E):
 n=len(w)
 with localcontext() as c:
  c.prec=prec;c.rounding=ROUND_FLOOR if lower else ROUND_CEILING;c.Emin=-999999999;c.Emax=999999999;z=D(0);one=D(1);half=one/2;rr=D(M.reserve)/D(M.total);atomw={r:D(r)/D(M.total)for _,r in M.atoms}
  def inv(p,q):return one if p==q else PL[q]/PU[p] if lower else PU[q]/PL[p]
  t,d=M.rows[j];T=[D(v)/D(sum(t))for v in t];K=[D(v)/D(sum(d))for v in d];DW=tuple(M.G.tok.words[k]for k in (M.G.source_delims if j==0 else M.G.query_delims));B=[z]*(n+1);B[0]=one;S=[]
  for k,q in enumerate(M.G.templates):
   op=[]
   for i,a in enumerate(q.anchors):
    if i:op.append(None)
    op.append(a)
   S.append((op,[[z]*(n+1)for _ in range(len(op)+1)],[z]*len(op)))
  final=z
  for i in range(n+1):
   v=z;N,J=E[i]
   for k,(ops,V,C) in enumerate(S):
    V[0][i]+=B[i]*T[k]
    for h,a in enumerate(ops):
     x=V[h][i]
     if a is not None:
      if x and w.startswith(a,i):q=i+len(a);V[h+1][q]+=x*inv(i,q)
     else:
      if (k,h//2)==ro and N and x:
       X=x/D(N+1)
       for q,r in J:V[h+1][q]+=X*D(r)*inv(i,q)
       x=X
      C[h]=C[h]*half+x*rr;V[h+1][i]+=C[h]*half
      if x:
       for q,r in A[i]:V[h+1][q]+=x*atomw[r]*inv(i,q)
    v+=V[-1][i]
   if i==n:final=v*K[0]
   elif v:
    for k,a in enumerate(DW):
     if w.startswith(a,i):q=i+len(a);B[q]+=v*K[k+1]*inv(i,q)
  if not final.is_finite()or final<=0:raise ArithmeticError('positive ratio interval unresolved')
  return final

def bind_old(G,ppcp,oldcp,lam):
 R=Reader(oldcp);assert R.raw(4)==b'JMR1' and R.blob()==ppcp and R.blob()==b'JAG1'+blob(G.wire());a,b=R.uint(),R.uint();assert F(a,b)==lam;finish(R,oldcp)

def run(I,G,ppcp,ledger,oldcp,ri,ro,mode,lam):
 bind_old(G,ppcp,oldcp,lam)
 t=time.monotonic();n=sum(len(a)+len(b)for a,b in I);assert ledger[:4]==b'PBI1'and struct.unpack_from('<Q',ledger,4)[0]==n and len(ledger)==12+32*n;p=4;V=[]
 for _ in range(6):v,p=get(ppcp,p);V.append(v)
 assert p==len(ppcp);L=((V[2],V[3]),(V[4],V[5]));M=Adaptive(G);bank=Bank(G,ri,ro,mode);prec=(n*128).bit_length();pos=12;F0=[[Counter(),Counter()]for _ in range(3)];FJ=[[Counter(),Counter()]for _ in range(2)];P=[b'RDR1'+blob(oldcp)+u(ro[0])+u(ro[1]),b'RCR1'+blob(oldcp)+u(mode)+u(ri[0])+u(ri[1])+u(ro[0])+u(ro[1])];cnt=0
 def add(C,x):C[x.numerator]+=1;C[x.denominator]-=1
 for a,b in I:
  bank.frame()
  for j,w in enumerate((a,b)):
   rows=tuple(struct.iter_unpack('<QqQq',ledger[pos:pos+32*len(w)]));pos+=32*len(w);PL=prefix_inv(rows,prec,True);PU=prefix_inv(rows,prec,False);A=M.matches(w);E=bank.prepare(w,j);a2,b2=L[j];r=F((a2+b2)**(len(w)+1),a2*b2**len(w));q=[]
   for k in range(3):
    if k==0:l=ratio(M,w,j,A,PL,PU,prec,True);h=ratio(M,w,j,A,PL,PU,prec,False)
    else:l=extended(M,w,j,A,PL,PU,prec,True,ro,E[k-1]);h=extended(M,w,j,A,PL,PU,prec,False,ro,E[k-1])
    v=(1-lam+lam*F(l)*r,1-lam+lam*F(h)*r);assert 0<v[0]<=v[1];q.append(v)
   for k,v in enumerate(q):add(F0[k][0],v[0]);add(F0[k][1],v[1]);
   for k,v in enumerate(q[1:]):add(FJ[k][0],v[0]/q[0][1]);add(FJ[k][1],v[1]/q[0][0]);
   M.update(w,j);cnt+=1
  if cnt%200==0:print('complete fields',cnt,'seconds',round(time.monotonic()-t,2),flush=True)
 assert pos==len(ledger)
 def interval(A):return [float(bounded(A[0].items(),F(1,128))[0]),float(bounded(A[1].items(),F(1,128))[1])]
 out=[]
 for k,p in enumerate(P):
  raw=interval(FJ[k]);fee=8*(len(p)-len(oldcp));out.append(dict(mode=('direct_role','causal_context')[k],cp_bytes=len(p),additional_fee_bits=fee,raw_delta_bits=raw,paid_delta_bits=[v-fee for v in raw],total_raw_ratio_vs_ppm=interval(F0[k+1])));
 R=dict(scope='actual full source+query TRAIN latent grammar proper causal raw-prefix role donor; old fixed shared gate, all paths, old model and same target role direct control; no answer or frozen test',fields=cnt,old_cp_bytes=len(oldcp),old_raw_ratio_vs_ppm=interval(F0[0]),context_input_role=ri,output_role=ro,context_mode=mode,observations=dict(bank.uses),results=out,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return R,P
if __name__=='__main__':
 I=fields();G=Grammar.read(Path(sys.argv[1]).read_bytes());oldcp=Path(sys.argv[2]).read_bytes();Q=json.loads(Path(sys.argv[3]).read_text())['best'];ri=tuple(Q['input_role']);ro=tuple(Q['output_role']);mode=0 if Q['mode']=='frame'else 1;lam=F(*json.loads(Path(sys.argv[4]).read_text())['best']['rate']);R,P=run(I,G,descriptor(I)[0],Path('recovered_ppm_byte.private.bin').read_bytes(),oldcp,ri,ro,mode,lam);Path(sys.argv[5]+'.json').write_text(json.dumps(R,indent=2));
 for k,p in enumerate(P):Path(sys.argv[5]+f'.{k}.private.bin').write_bytes(p)
 print(json.dumps(R))
