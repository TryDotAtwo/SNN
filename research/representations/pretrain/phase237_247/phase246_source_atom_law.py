"""Proper causal compound source atom pretraining law. At actual
first-delimiter segment each token boundary selects old JML byte/STOP
with fixed positive reserve or one nonempty prior learned atom. Atom
emission truncates at first delimiter; all possible tokenizations are
marginalized. After every actual symbol shadow old observer advances;
prior provider inserts only completed delimiter. No answer/TEST.
"""
import sys,time,json,base64,resource,math
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from phase244_latent_key_geometry import load
from phase234_query_library import decode as decode_base
from phase194_joint_local import read_jml
from jml_symbol_mass import symbol_masses,first_delimiter_segments
from predictive_state_operations import ticks,Work,Refused
from phase165_joint_raw_grammar import blob
from raw_lexical_odds import put
from causal_native_package import Reader,finish

def wire(base,src,rate):
 assert 0<rate<1 and src and tuple(sorted(set(src)))==tuple(src)
 return b'JSA1'+blob(base)+put(len(src))+b''.join(put(i)for i in src)+put(rate.numerator)+put(rate.denominator)
def decode(z):
 R=Reader(z);assert R.raw(4)==b'JSA1';base=R.blob();old,K,G,D,w=decode_base(base);src=tuple(R.uint()for _ in range(R.uint()));r=F(R.uint(),R.uint());assert all(i<len(K.ops)and K.ops[i].arity==1 for i in src);finish(R,wire(base,src,r));return base,K,G,src,r

def edges(w,st,old,C):
 n=len(w);N=sum(C.values());A=[]
 if not N:return None
 for i in range(n):
  D=defaultdict(int)
  for a,c in C.items():
   j=i+len(a)
   if j<=n and w.startswith(a,i):D[j]+=c
   elif not st and j>n and a.startswith(w[i:]):D[n]+=c
  p=q=F(1);Q=[]
  for j in range(i+1,n+1):
   lo,hi=old[j-1];p*=lo;q*=hi
   if j in D:
    r=F(D[j],N);Q.append((j,r/q,r/p))
  A.append(tuple(Q))
 return n,st,tuple(A)

def build(X,pp,g,pbi,rli,G,bank,src,sec,records):
 D=tuple(G.tok.words[i]for i in G.source_delims);W=Work(sys.maxsize,records,sec);R=[];F0=[];frames=0;nedges=0;known=0;bytes0=0
 for i,j,P in symbol_masses(X,pp,F(*g),pbi,rli,trusted=True,select=(0,)):
  s=X[i][0];C=Counter()
  for a,b,st in first_delimiter_segments(s,D):
   w=s[a:b];z=edges(w,st,P[a:b],C);R.append(z)
   if z is None:F0.append(None)
   else:
    n,st,A=z;nedges+=sum(map(len,A));known+=1;F0.append((n,st,tuple(tuple((j,float(lo),float(hi))for j,lo,hi in B)for B in A)))
   if not st:
    for k in src:
     x=bank.apply(k,(w,))
     if x:C[x]+=1
   bytes0+=len(w)+int(st);W.charge(1,records=3*len(R)+3*nedges,kind='actual retained sparse segment tokenization')
  frames+=1
  if frames%100==0:print('atom ledger',frames,known,nedges,flush=True)
 return tuple(R),tuple(F0),frames,bytes0,known,nedges

def floating(R,a):
 z=0.;d=0.
 for r in R:
  if r is None:continue
  n,st,A=r;P=[0.]*(n+1);D=[0.]*(n+1);P[0]=1.
  for i in range(n):
   p=P[i];q=D[i];P[i+1]+=(1-a)*p;D[i+1]+=(1-a)*q-p
   for j,l,h in A[i]:P[j]+=a*h*p;D[j]+=h*(p+a*q)
  z+=math.log2(P[n]);d+=D[n]/P[n]
  if st:z+=math.log2(1-a);d-=1/(1-a)
 return z,d

def exact(R,a,bits):
 z=h=0
 for r in R:
  if r is None:continue
  n,st,A=r;P=[F(0)]*(n+1);Q=[F(0)]*(n+1);P[0]=Q[0]=F(1)
  for i in range(n):
   P[i+1]+=(1-a)*P[i];Q[i+1]+=(1-a)*Q[i]
   for j,l,u in A[i]:P[j]+=a*l*P[i];Q[j]+=a*u*Q[i]
  l,u=P[n],Q[n]
  if st:l*=1-a;u*=1-a
  z+=ticks(l,bits)[0];h+=ticks(u,bits)[1]
 return z,h

def run(sec,records):
 t=time.perf_counter();X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open('prontoqa_train_inputs.jsonl')));base,bank,G,D,w,pp,g,src=load();pbi=Path('phase170_ppm_byte.private.bin').read_bytes();rli=Path('phase192_structured_local_ratio.private.bin').read_bytes();R,F0,frames,N,known,ne=build(X,pp,g,pbi,rli,G,bank,src,sec,records);assert frames==len(X);dt=time.perf_counter()-t
 # Data-rate resolution from actual target count; numerical candidate
 # direction only, not global concavity or exclusion claim.
 l=0.;h=1.;offers={F(1,N),F(N-1,N)};neutral=floating(F0,0)[1]
 while (h-l)*N>1:
  a=(l+h)/2;_,d=floating(F0,a)
  if d>0:l=a
  else:h=a
 a=(l+h)/2
 for den in (N,127,16383):
  q=F(a).limit_denominator(den)
  if 0<q<1:offers.add(q)
 # Near-neutral positive or source-derived optimum proposals, avoid
 # near-one if no support claimed; same exact positive law.
 offers=sorted(offers,key=lambda a:floating(F0,float(a))[0],reverse=True);bits=24;S=1<<bits;out=[];best=None
 for rate in offers:
  if time.perf_counter()-t>sec and best is not None:break
  lo,hi=exact(R,rate,bits);cp=wire(base,src,rate);fee=8*(len(cp)-len(base))*S;z=(lo-fee,hi-fee,cp,rate);out.append(dict(rate=[rate.numerator,rate.denominator],bytes=len(cp),paid_bits=[z[0]/S,z[1]/S]));print('atom rate',out[-1]['paid_bits'],flush=True)
  if best is None or z[0]>best[0]:best=z
 result=dict(scope='actual TRAIN proper causal source compound atom generator, normalized occurrence tickets on prior learned operations, all target paths marginalized, same JQG2 query/answer unchanged; no TEST',frames=frames,source_events=len(R),nonempty_provider_events=known,matched_atom_edges=ne,old_raw_symbol_events=N,neutral_derivative_proposal=neutral,ledger_seconds=dt,rate_offers=out,winner=best[0]>0,verified=False)
 if best[0]>0:
  b,K,G,ops,r=decode(best[2]);assert b==base;V,_,f,_,_,_=build(X,pp,g,pbi,rli,G,K,ops,sec,records);assert f==len(X)and V==R;lo,hi=exact(V,r,bits);fee=8*(len(best[2])-len(base))*S;assert (lo-fee,hi-fee)==best[:2];Path('phase246_source_atom.private.bin').write_bytes(best[2]);result.update(best_paid_bits=[best[0]/S,best[1]/S],best_bytes=len(best[2]),verified=True)
 result.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return result
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase246_source_atom_law.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
