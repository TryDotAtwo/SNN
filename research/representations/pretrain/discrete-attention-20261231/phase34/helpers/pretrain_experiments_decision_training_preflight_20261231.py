"""Exact source-free normalized WMP ticket transfer feasibility preflight.
Uses only existing FIT target-probability matrix, no raw or heldout records.
Complete line curvature and interval factor certificates; positive candidate
directions passed to decision optimizer, unresolved distinct from reject.
"""
import sys,json,gzip,math,time,hashlib,collections,resource
from pathlib import Path
from fractions import Fraction as F
from decision import *
sys.path.insert(0,'/tmp/asta_jointcg.b4c1uA')
import qrnn as Q
ROOT=Path('/workspace/scratch/d8164a286e1c')
def qcmp(C):
 a=Q.Score();b=Q.Score();a.N=b.N=1;a.Z=Counter({x:-n for x,n in C.items()if n})
 return Q.cmp(a,b)
def matrix():
 p=ROOT/'squall_multiworld_independent_matrix.json.gz';v=json.load(gzip.open(p));cp=(ROOT/'squall_multiworld_independent_refined_full.bin').read_bytes()
 n=int.from_bytes(cp[4:8],'little');mod=cp[12+n:];assert hashlib.sha256(mod).hexdigest()==v['module_sha'] and v['K']==len(v['incumbent']) and sum(v['incumbent'])==v['D']
 T=[]
 for row in v['rows']:
  e=row['exponents'];m=min(e);w=tuple(1<<(k-m)for k in e);p=tuple(F(int(n),int(d))for n,d in row['p'])
  T.append(Term(integerize(tuple(x*y for x,y in zip(w,p))),w,row['weight']))
 assert sum(t.weight for t in T)==v['row_count']
 return Likelihood(T,v['incumbent'],qcmp),v
def rank_preserving(lik):
 # Exact linear target-probability-vector equalities, including total tickets.
 K=len(lik.ref);basis={};used=[]
 def add(a,i):
  a=list(map(F,a))
  for j,r in sorted(basis.items()):
   if a[j]:
    z=a[j];a=[x-z*y for x,y in zip(a,r)]
  for j,x in enumerate(a):
   if x:
    basis[j]=[z/x for z in a];used.append(i);return
 add([1]*K,-1)
 for i,(t,(n,d))in enumerate(zip(lik.T,lik.R)):
  add([a*d-b*n for a,b in zip(t.a,t.b)],i)
  if len(basis)==K:break
 return dict(rank=len(basis),dimension=K-len(basis),witness_term_indices=used)
class Line:
 def __init__(self,lik,a,b):
  C=Counter();self.calls=0;self.bound_calls=0;self.curf=0
  for t,(n,d)in zip(lik.T,lik.R):
   for z,s,w in ((n,t.a[b]-t.a[a],t.weight),(d,t.b[b]-t.b[a],-t.weight)):
    if s:
     g=math.gcd(z,abs(s));C[(z//g,s//g)]+=w
  self.C=[(a,s,w)for(a,s),w in C.items()if w]
  self.a=a;self.b=b;self.cache={};self.max_factor_bits=0
 def compare(self,L,U=None,maximize=True):
  if U is None:U=L
  if L==U and L in self.cache:return self.cache[L]
  C=Counter()
  for a,s,w in self.C:
   d=(U if s*w>0 else L)if maximize else(L if s*w>0 else U)
   n=a+s*d;assert n>0
   self.max_factor_bits=max(self.max_factor_bits,n.bit_length(),a.bit_length())
   addfactor(C,n,a,w)
  z=qcmp(C)
  if L==U:self.calls+=1;self.cache[L]=z
  else:self.bound_calls+=1
  return z
 def concave(self,L,U,deadline):
  # f''(d) = - Σ w s²/(a+s d)², signed affine-factor bank.
  neg=[];pos=[]
  for a,s,w in self.C:
   l=a+s*L;u=a+s*U;assert min(l,u)>0
   if w>0:pos.append(F(w*s*s,max(l,u)**2))
   else:neg.append(F((-w)*s*s,min(l,u)**2))
  if not neg:return True,dict(type='no negative curvature',terms=len(pos))
  need=sum(neg,F(0))
  # exact positive subset/direct term certificate first, then outward dyadic.
  if any(x>=need for x in pos):return True,dict(type='one curvature term',terms=len(pos))
  if not pos:return False,dict(type='no positive terms')
  n=len(pos);p=0
  # smallest dyadic resolution with total one-ulp rounding ≤ actual opposing
  # curvature, no arbitrary tuning threshold.
  if need<n:
   p=max(0,(n*need.denominator//need.numerator).bit_length()-1)
   while F(n,1<<p)>need:p+=1
  # If ambiguous, refine only while resource remains. Nonzero exact gap at
  # least 2^-B by product of denominators; exact sum fallback at that precision.
  B=need.denominator.bit_length()+sum(x.denominator.bit_length()for x in pos)+n.bit_length()+1
  while True:
   d=1<<p;lo=sum((x.numerator*d)//x.denominator for x in pos);hi=lo+n
   if F(lo,d)>=need:return True,dict(type='outward curvature',precision=p,terms=n)
   if F(hi,d)<need:return False,dict(type='curvature bound failed',precision=p,terms=n)
   if time.perf_counter()>=deadline:return False,dict(type='curvature unresolved',precision=p,terms=n)
   if p>=B:
    v=sum(pos,F(0));return v>=need,dict(type='exact curvature equality fallback',precision=p,terms=n)
   p=min(B,max(p+1,p*2))
 def direction(self,end,concave,deadline):
  if not end:return [],[],0,0
  # Parameter direction u=1..abs(end); original delta=sign*u.
  step=1 if end>0 else -1;N=abs(end);ok=[];pending=[];reject=0
  def check(d):return self.compare(step*d)
  if not self.C:return [(min(step,end),max(step,end))],[],0,N
  if concave:
   if time.perf_counter()>=deadline:return [],[(min(step,end),max(step,end))],0,0
   a=check(1)
   if a<0:return [],[],N,0
   if N==1:return [(step,step)],[],0,1
   if time.perf_counter()>=deadline:return [(step,step)],[(min(2*step,end),max(2*step,end))],0,1
   b=check(N)
   if b>=0:return [(min(step,end),max(step,end))],[],0,N
   lo=1;hi=N
   while hi-lo>1:
    if time.perf_counter()>=deadline:
     return [(min(step,step*lo),max(step,step*lo))],[(min(step*(lo+1),step*(hi-1)),max(step*(lo+1),step*(hi-1)))],N-hi+1,lo
    m=(lo+hi)//2
    if check(m)>=0:lo=m
    else:hi=m
   return [(min(step,step*lo),max(step,step*lo))],[],N-lo,lo
  # General normalized nonconcave finite grid: exact independent monotone
  # ratio factors upper/lower on each interval, branch or singleton fallback.
  Q0=[(1,N)]
  while Q0:
   if time.perf_counter()>=deadline:
    pending.extend((min(step*l,step*u),max(step*l,step*u))for l,u in Q0);break
   l,u=Q0.pop();L,U=sorted((step*l,step*u))
   z=self.compare(L,U,True)
   if z<0:reject+=u-l+1;continue
   if l==u:ok.append((L,U));continue
   z=self.compare(L,U,False)
   if z>=0:ok.append((L,U));continue
   m=(l+u)//2;Q0.append((m+1,u));Q0.append((l,m))
  return ok,pending,reject,sum(u-l+1 for l,u in ok)
def run(seconds):
 st=time.perf_counter();deadline=st+seconds;lik,v=matrix();rank=rank_preserving(lik);t=tuple(v['incumbent']);K=len(t);rows=[];possible=[]
 print(json.dumps(dict(kind='INIT',K=K,D=sum(t),terms=len(lik.T),weighted=lik.N,rank=rank,prep=time.perf_counter()-st,exact_matrix_sha=hashlib.sha256((ROOT/'squall_multiworld_independent_matrix.json.gz').read_bytes()).hexdigest(),source_sha=v['exact_source_sha'],module_sha=v['module_sha'])),flush=True)
 expected=reject=confirmed=unresolved=0
 for a in range(K):
  for b in range(a+1,K):
   # Positive fallback remains even k0=0 because each WMP program uses
   # positive common raw noise fallback (255/256 native; 1/256 raw).
   L=-t[b];U=t[a];expected+=U-L
   if time.perf_counter()>=deadline:
    unresolved+=U-L;rows.append(dict(a=a,b=b,L=L,U=U,status='not admitted',pending=[[L,-1],[1,U]]));continue
   z=Line(lik,a,b);ok=[];pending=[];rej=conf=0
   # Tighten curvature separately in each direction; don't require both.
   s=[]
   for e in (L,U):
    if not e:continue
    c,meta=z.concave(min(0,e),max(0,e),deadline);s.append(dict(end=e,concave=c,**meta))
    x,y,r,q=z.direction(e,c,deadline);ok+=x;pending+=y;rej+=r;conf+=q
   assert rej+conf+sum(u-l+1 for l,u in pending)==U-L
   reject+=rej;confirmed+=conf;unresolved+=sum(u-l+1 for l,u in pending)
   row=dict(a=a,b=b,L=L,U=U,affine_factors=len(z.C),curvature=s,feasible=ok,pending=pending,reject=rej,confirm=conf,exact_points=z.calls,bounds=z.bound_calls,max_factor_bits=z.max_factor_bits,wall=time.perf_counter()-st)
   rows.append(row);print(json.dumps(row),flush=True)
   Q.LOGCACHE.clear()
 assert reject+confirmed+unresolved==expected
 result=dict(kind='PREFLIGHT',expected_nonzero_transfers=expected,strict_nll_reject=reject,exact_feasible=confirmed,unresolved=unresolved,complete=unresolved==0,rank=rank,
   terms=len(lik.T),weighted=lik.N,rows=rows,wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exact_cmp=dict(Q.COUNTS))
 Path(__file__).with_name('preflight.json').write_text(json.dumps(result));print(json.dumps({k:v for k,v in result.items()if k!='rows'}),flush=True)
if __name__=='__main__':run(float(sys.argv[1]))

