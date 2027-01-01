"""Frozen model comparison on NEW independently generated raw INPUT pairs.
Only source/query bytes, no output labels. Every new pair restores the
same trained state; within-pair adaptive memory/old state is causal,
never carry across independent test pairs. No candidate selection.
"""
from pathlib import Path
from recovered_source_base import fields
from recovered_portable_role_checkpoint import restore
from causal_native_package import Reader,blob,u as uint,finish
from recovered_ppm_reader import Reader as PPMReader
from recovered_causal_role_grammar import Bank,Adaptive,extended
from recovered_role_state_codec import direct_read
from phase170_ppm_reserve_grammar import ratio
from fractions import Fraction as F
from decimal import Decimal as D,localcontext,ROUND_FLOOR,ROUND_CEILING
from big_factor_log_intervals import bounded
from collections import Counter,defaultdict
from copy import deepcopy
import sys,json,base64,hashlib,time,resource

def sha(w):return hashlib.sha256(w).hexdigest()
def getpairs(p):return tuple(tuple(base64.b64decode(row[k],validate=True)for k in ('source','query'))for row in map(json.loads,Path(p).read_text().splitlines()))
def clone_ppm(p):
 P=PPMReader(p.M);P.C={k:Counter(v)for k,v in p.C.items()};P.used=p.used;P.last=p.last;P.fields=p.fields;P.offset=p.offset;P.dropped=p.dropped;assert P.reset_boundary();return P
def clone_grammar(g):
 M=Adaptive(g.G);M.rows=g.rows;M.reserve=g.reserve;M.total=g.total;M.atoms=g.atoms;M.trie=deepcopy(g.trie);M.counts=Counter(dict(g.atoms));return M

def evaluate(z,direct,inputs,prereg,out):
 t=time.monotonic();assert sha(z)==prereg['frozen_rcp_sha256']and sha(direct)==prereg['frozen_direct_state_sha256'];cp,P0,G,C,ri,ro=restore(z);A0=direct_read(direct,tuple(w for w,n in G.atoms));assert sha(cp)==prereg['context_cp_sha256'];r=Reader(cp);assert r.raw(4)==b'RCR1';old=r.blob();assert sha(old)==prereg['old_cp_sha256'] and r.uint()==0 and (r.uint(),r.uint())==ri and(r.uint(),r.uint())==ro;finish(r,cp);assert sha(b'RDR1'+blob(old)+uint(ro[0])+uint(ro[1]))==prereg['direct_cp_sha256'];r=Reader(old);assert r.raw(4)==b'JMR1';r.blob();r.blob();lam=F(r.uint(),r.uint());finish(r,old);assert lam==F(*prereg['fixed_outer_gate']);mode=0;raw=sum(len(a)+len(b)for a,b in inputs);prec=(raw*128).bit_length();tot=[Counter(),Counter()];R=[[[Counter(),Counter()]for _ in range(3)]for _ in range(2)];diff=[[[Counter(),Counter()]for _ in range(2)]for _ in range(2)];C0=[0,0];sign=Counter();bytes0=[0,0];maxw=0
 def add(C,x,s=1):C[x.numerator]+=s;C[x.denominator]-=s
 def interval(A):return [float(bounded(A[0].items(),F(1,128))[0]),float(bounded(A[1].items(),F(1,128))[1])]
 done=0
 for n,(a,b) in enumerate(inputs,1):
  if time.monotonic()-t>prereg['wall_limit_seconds']:break
  P=clone_ppm(P0);M=clone_grammar(G);B=Bank(G.G,ri,ro,mode);B.C=defaultdict(Counter,{x:Counter(v)for x,v in C.items()});B.N=Counter({x:sum(v.values())for x,v in C.items()});B.direct=Counter(A0);B.direct_n=sum(A0.values());B.frame();pair=[F(1),F(1)];
  for j,w in enumerate((a,b)):
   h=P.M.h[j];X=[F(1)];NLL=tot[j];bytes0[j]+=len(w);maxw=max(maxw,len(w));
   # Directed prefix products can use the actual exact PPM probability
   # at each byte from same frozen owner, no teacher lookahead.
   for y in w:
    v=P.observe(y);add(NLL,v,-1);X.append(X[-1]*(1-h)/v)
   add(NLL,P.observe(256),-1)
   with localcontext()as c:
    c.prec=prec;c.rounding=ROUND_FLOOR;PL=[D(v.numerator)/D(v.denominator)for v in X]
   with localcontext()as c:
    c.prec=prec;c.rounding=ROUND_CEILING;PU=[D(v.numerator)/D(v.denominator)for v in X]
   A=M.matches(w);E=B.prepare(w,j);r=F(1,1)/((1-h)**len(w)*h);Q=[]
   for k in range(3):
    if k==0:l=ratio(M,w,j,A,PL,PU,prec,True);u=ratio(M,w,j,A,PL,PU,prec,False)
    else:l=extended(M,w,j,A,PL,PU,prec,True,ro,E[k-1]);u=extended(M,w,j,A,PL,PU,prec,False,ro,E[k-1])
    q=(1-lam+lam*F(l)*r,1-lam+lam*F(u)*r);assert 0<q[0]<=q[1];Q.append(q);add(R[j][k][0],q[0]);add(R[j][k][1],q[1])
   for k in (0,1):add(diff[j][k][0],Q[2][0]/Q[k][1]);add(diff[j][k][1],Q[2][1]/Q[k][0]);
   pair[0]*=Q[2][0]/Q[1][1];pair[1]*=Q[2][1]/Q[1][0];M.update(w,j);C0[j]+=1
  sign['context_better_direct_pairs']+=pair[0]>1;sign['direct_better_context_pairs']+=pair[1]<1;sign['unresolved_or_equal_pairs']+=pair[0]<=1<=pair[1]
  done=n
  if n%50==0:print('complete independent pairs',n,'of',len(inputs),'seconds',round(time.monotonic()-t,2),flush=True)
 def sumrow(A,B):return Counter({k:A[k]+B[k]for k in A.keys()|B.keys()})
 def segment(j):
  T=tot[j]if j<2 else sumrow(*tot);p=bounded(T.items(),F(1,128));P=[float(p[0]),float(p[1])];Q=[];V=[]
  for k in range(3):
   v=R[j][k]if j<2 else [sumrow(R[0][k][0],R[1][k][0]),sumrow(R[0][k][1],R[1][k][1])];g=interval(v);Q.append(dict(model=('old_grammar','direct_role','contextual_role')[k],raw_gain_vs_ppm=g,NLL_bits=[P[0]-g[1],P[1]-g[0]]))
  for k in range(2):
   v=diff[j][k]if j<2 else[sumrow(diff[0][k][0],diff[1][k][0]),sumrow(diff[0][k][1],diff[1][k][1])];g=interval(v);V.append(dict(comparator=('old_grammar','direct_role')[k],context_raw_delta=g))
  return dict(fields=C0[j]if j<2 else sum(C0),raw_bytes=bytes0[j]if j<2 else sum(bytes0),ppm_NLL_bits=P,models=Q,comparisons=V)
 R0=dict(scope='frozen independently generated new raw input-only pairs, not reasoning or answer accuracy; exact training checkpoint reset PER PAIR, causal within-pair adaptive state, all paths and STOP',pairs=done,expected_pairs=len(inputs),complete=done==len(inputs),input_bytes=sum(bytes0),longest_field=maxw,segments={k:segment(j)for j,k in enumerate(('source','query','whole_pair'))},paired_sign_counts=dict(sign),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);print(json.dumps(R0));Path(out).write_text(json.dumps(R0,indent=2));return R0
if __name__=='__main__':
 p=json.loads(Path(sys.argv[1]).read_text());assert sha(Path(__file__).read_bytes())==p['evaluator_sha256'];assert all(sha(Path(k).read_bytes())==h for k,h in p['dependencies_sha256'].items());z=Path(sys.argv[2]).read_bytes();d=Path(sys.argv[3]).read_bytes();raw=getpairs(sys.argv[4]);evaluate(z,d,raw,p,sys.argv[5])
