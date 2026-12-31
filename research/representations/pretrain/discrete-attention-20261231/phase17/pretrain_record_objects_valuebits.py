"""Training-only sufficient statistics for a proper low-bit value representation.
General byte+END code: 0 terminates, 1 then eight literal byte bits continues.
No task labels or handcrafted characters other than the frozen two separators.
"""
import math
from collections import Counter,defaultdict
from pretrain_record_objects_fit import unpack
from pretrain_value_selector import vi,LN2
from pretrain_record_objects_base import add
from pretrain_record_objects_compiled import Writers
def path(w,closed=True):
 v=1;out=[v]
 for x in w:
  v=v*2+1;out.append(v)
  for a in range(7,-1,-1):v=v*2+((x>>a)&1);out.append(v)
 if closed:out.append(v*2)
 return out
def logs_bg(bg,context,w,closed=True):
 # Complete/prefix raw spelling cylinder under the frozen byte background.
 C=bytes(context);d=bg.S;L=0.;out=[0.]
 for x in w:
  p=bg.wb.vector(C);weights=[0. if a in d else k for a,k in enumerate(p)];out.append(L+math.log(math.fsum(weights)))
  for a in range(7,-1,-1):
   lo=(x>>a)<<a;mass=math.fsum(weights[lo:lo+(1<<a)]);out.append(L+math.log(mass))
  L+=math.log(p[x]);C=(C+bytes([x]))[-bg.wb.order:]
 if closed:
  p=bg.wb.vector(C);out.append(L+math.log(sum(p[x] for x in d)))
 return out
class Hist:
 def __init__(self):self.c=Counter();self.n=0;self.leaves=set()
 def write(self,w,n):
  self.n+=1;self.leaves.add(w);self.c.update(n)
def coef(h0,h1,odds):
 a=h0.n;b=h1.n;ua=len(h0.leaves);ub=len(h1.leaves);d0=ua/(a+ua) if a else 1.;d1=ub/(b+ub) if b else 1.
 if odds>=0:t=1/(1+math.exp(-odds))
 else:f=math.exp(odds);t=f/(1+f)
 return (1-t)+t*d1*d0,t*d1/(a+ua) if a else 0.,t/(b+ub) if b else 0.
def stat(docs,bg,head):
 H=unpack(head);S=defaultdict(float);hits=Counter();terms=set();V=Counter();exact=defaultdict(float);Z=0.;N=0;diff=0.;NALL=0
 for doc in docs:
  mem=Writers(bg,H);T=defaultdict(Hist);P=defaultdict(Hist);odds=0.;t=0
  for ctx,pre,y,closed,lp,m in bg.events(doc):
   prog,j=H.get(ctx,(None,0));v,_=mem.read(prog,pre);A=P[ctx[1]];B=T[ctx];yy=path(y,closed);raw=t;ctx0=doc[max(0,t-bg.wb.order):t]
   # Signed truth likelihood for every stopped native prefix tree.
   if prog is not None and prog[0]==3 and v is not None:
    N+=1;f=j/256;miss=math.log1p(-f);lf=math.log(f);cc,w0,w1=coef(A,B,odds);nn=path(v);pp=logs_bg(bg,ctx0,v)
    for i,(n,lg) in enumerate(zip(nn,pp)):
     em=w0*A.c[n]+w1*B.c[n];cl=add(math.log(cc)+lg,math.log(em) if em else -math.inf)
     if i<len(yy):yes=yy[i]==n
     else:yes=not closed and nn[len(yy)-1]==yy[-1]
     g=add(miss,lf-max(cl,lp)) if yes else miss
     S[n]+=g;hits[n]+=1
    if v==y and closed:diff=max(diff,abs(cl-lp))
    V[v]+=1;terms.add(nn[-1]);exact[v]+=g;Z+=g
   if closed:
    # Update whole-document Bayes odds after this actual completed field only.
    l=0.
    for i in range(t,t+len(y)):z,_=bg.pr(doc,i);l+=math.log(z)
    _,sm=bg.pr(doc,t+len(y));l+=math.log(sm)
    def lift(h,prev):
     if not h.n:return prev
     u=len(h.leaves);c=h.c[yy[-1]];return add(math.log(c) if c else -math.inf,math.log(u)+prev)-math.log(h.n+u)
    h=lift(B,lift(A,l));odds+=h-l;A.write(y,yy);B.write(y,yy);mem.field(y)
    if m==10:mem.record(pre+(y,))
    t+=len(y)+1
   else:t+=len(y)
   NALL+=1
 return S,hits,terms,V,exact,dict(all_fields=NALL,keyed_occurrences=N,unique_offered_values=len(V),trie_nodes=len(S),full_value_gain_nats=Z,exact_field_denominator_check=diff)
def tree_wire(split):
 # Canonical preorder 1=split,0=stop; literal bit number and padded payload.
 bits=[];stack=[1]
 while stack:
  n=stack.pop();x=int(n in split);bits.append(x)
  if x:stack.extend((2*n+1,2*n))
 out=bytearray((len(bits)+7)//8)
 for i,x in enumerate(bits):out[i//8]|=x<<(7-i%8)
 return b'VB1'+vi(len(bits))+bytes(out)
def fit(S,terms,L):
 D={};back={}
 # Numerical DP, exact optimizer of stated finite structural problem in real arithmetic.
 for n in sorted(S,reverse=True):
  val=[-math.inf,S[n]];who=[None,None]
  if n not in terms:
   a=D.get(2*n,[-math.inf,0.]);b=D.get(2*n+1,[-math.inf,0.]);M=min(L,len(a)+len(b)-2);val.extend([-math.inf]*(M-1));who.extend([None]*(M-1))
   for u in range(1,min(len(a),M)):
    for v in range(1,min(len(b),M-u+1)):
     z=a[u]+b[v]
     if z>val[u+v]:val[u+v]=z;who[u+v]=u
  D[n]=val;back[n]=who
 def recover(n,l,sp):
  if l==1:return
  sp.add(n);k=back[n][l];recover(n*2,k,sp);recover(n*2+1,l-k,sp)
 out=[]
 for bits in range((L-1).bit_length()+1):
  cap=min(1<<bits,len(D[1])-1)
  def bytesize(k):
   n=2*k-1;return 3+len(vi(n))+(n+7)//8
  k=max(range(1,cap+1),key=lambda i:(D[1][i]-bytesize(i)*8*LN2,-i));sp=set();recover(1,k,sp);wire=tree_wire(sp)
  assert len(wire)==bytesize(k)
  out.append(dict(allowed_payload_bits=bits,actual_payload_bits=(k-1).bit_length(),leaves=k,raw_gain_nats=D[1][k],actual_wire_bytes=len(wire),net_nats=D[1][k]-len(wire)*8*LN2,wire_hex=wire.hex()))
 return out
