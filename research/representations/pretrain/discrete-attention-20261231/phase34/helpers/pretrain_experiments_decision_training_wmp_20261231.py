"""One authorized FIT-only decision pass using exact pre-certified feasible transfers.
Frozen WMP input-only component laws and code; no new program or target feature.
Complete MAP decisions over finite native supports + tie-min raw base mode.
"""
import sys,json,time,math,struct,hashlib,heapq,collections,base64,gzip,resource
from pathlib import Path
from fractions import Fraction as F
from decision import *
from preflight import ROOT,matrix,qcmp
sys.path.insert(0,str(ROOT))
from multiworld_role_deploy import load,pack
from multiworld_role_learner import wire
from native_span_roles import terms
def sha(b):return hashlib.sha256(b).hexdigest()
def mode_tie(B):
 # Exact reverse max-product shortest path over 257 raw contexts+terminal.
 # Positive edges<1; reverse Dijkstra provides optimal suffix masses, then
 # lex-min reconstruct by stopping first at equal optimum else smallest byte.
 best=[F(0)]*258;best[257]=F(1);H=[(-F(1),257)];done=set()
 while H:
  p,v=heapq.heappop(H);p=-p
  if p!=best[v]or v in done:continue
  done.add(v)
  if v==256:continue # BOS never an emitted byte
  for u in range(257):
   if u in done:continue
   a=B.token(u,256 if v==257 else v)*p
   if a>best[u]:best[u]=a;heapq.heappush(H,(-a,u))
 assert all(x>0 for x in best[:257])
 out=bytearray();u=256;seen=set()
 while B.token(u,256)!=best[u]:
  assert u not in seen;seen.add(u)
  y=next(y for y in range(256)if B.token(u,y)*best[y]==best[u]);out.append(y);u=y
 z=bytes(out);assert B.p(z)==best[256]
 return z,best[256]
def exponent(m,q):
 w=set(terms(q));e=[0]*len(m.k)
 for s,j,x in m.F:
  if s in w:e[j]+=x
 return e
def signature(ps,e):return (tuple((x.numerator,x.denominator)for x in ps),tuple(e))
def process_row(m,q,T,y,e,weights,t,mode,lines,stats):
 st=time.perf_counter();G=m.world(q,T);stats['world_sec']+=time.perf_counter()-st
 alpha=F(m.noise,256);beta=1-alpha;B=m.B;Y=B.p(y)
 ps=[Y]+[beta*Y+alpha*g.get(y,F(0))for g in G];sig=signature(ps,e)
 keys={mode,y}
 for g in G:keys.update(z for z,v in g.items()if v)
 stats['total_output_candidates']+=len(keys)
 # If target absent from all actual finite supports, positive common raw
 # branch and tie-min base mode rule it out for every possible ticket.
 if y!=mode and all(not g.get(y,0)for g in G):
  stats['no_native_target_support_rows']+=1;return False,[None]*len(lines),sig
 stats['possible_target_rows']+=1;st=time.perf_counter()
 C=[F(weights[0])]+[beta*w for w in weights[1:]]
 def coef(z):
  p=B.p(z);return tuple([p*C[0]]+[p*C[j]+alpha*weights[j]*G[j-1].get(z,F(0))for j in range(1,len(t))])
 # Exact affine-output quotient, target-independent lex tie representative.
 A={};target_rep=None
 for z in sorted(keys):
  k=coef(z)
  if k not in A:A[k]=z
  if z==y:target_rep=A[k];Yv=k
 stats['quotiented_output_rows']+=len(A);stats['quotient_duplicates']+=len(keys)-len(A)
 if target_rep!=y:
  stats['target_tie_dominated_rows']+=1;stats['margin_sec']+=time.perf_counter()-st;return False,[None]*len(lines),sig
 values=[(dot(k,t),z,k)for k,z in A.items()];winner=max(values,key=lambda r:(r[0],bytes(255-v for v in r[1])+b'\xff')) # overwritten by exact smallest tie below
 mx=max(r[0]for r in values);winner=min((r for r in values if r[0]==mx),key=lambda r:r[1]);base_ok=winner[1]==y
 # Componentwise domination by the baseline top output is input-only, safe
 # for every nonnegative ticket; tie earlier requires strict at all experts.
 W=winner[2];values.sort(key=lambda r:(-r[0],r[1]));intervals=[(L,U)for a,b,L,U,ds in lines]
 for v,z,k in values:
  if z==y:continue
  if z!=winner[1]and all(a>=b for a,b in zip(W,k))and (winner[1]<z or all(a>b for a,b in zip(W,k))):
   # If winner=y this is immediate target dominance; else z cannot be MAP.
   stats['component_dominated_competitors']+=1;continue
  # This competitor's true rational margin in all ticket components.
  c=integerize(tuple(a-b for a,b in zip(Yv,k)));m0=dot(c,t)-(z<y)
  stats['exact_competitor_margins']+=1;left=0
  for i,(a,b,L,U,ds)in enumerate(lines):
   I=intervals[i]
   if I is None:continue
   l,u=I;s=c[b]-c[a]
   if s>0:l=max(l,ceildiv(-m0,s))
   elif s<0:u=min(u,m0//(-s))
   elif m0<0:l=u+1
   stats['interval_updates']+=1
   intervals[i]=(l,u)if l<=u else None
   left+=l<=u
  if not left:break
 stats['margin_sec']+=time.perf_counter()-st
 return base_ok,intervals,sig
def run(total):
 st=time.perf_counter();P=json.load(open(Path(__file__).with_name('preflight.json')));assert P['complete'];priorwall=P['wall'];deadline=st+max(0,total-priorwall)
 lik,M=matrix();v=tuple(M['incumbent']);K=len(v);old=(ROOT/'squall_multiworld_independent_refined_full.bin').read_bytes();m=load(old);assert tuple(m.k)==v and 0<m.noise<256
 path=ROOT/'critic_squall_bulk_result.json.fit.json';assert sha(path.read_bytes())==M['exact_source_sha']
 z=json.loads(path.read_text());z=z['groups']if isinstance(z,dict)else z
 lines=[]
 for r in P['rows']:
  A=[d for l,u in r.get('feasible',[])for d in range(l,u+1)]
  if A:lines.append((r['a'],r['b'],min(A),max(A),A))
 assert sum(len(a[-1])for a in lines)==P['exact_feasible']
 C=[[[0]*(U-L+2)for k in range(3)]for a,b,L,U,ds in lines];groups=[[0]*(U-L+2)for a,b,L,U,ds in lines]
 def update(h,i,I,weight=1):
  if I is None:return
  L=lines[i][2];l,u=I;h[l-L]+=weight;h[u-L+1]-=weight
 mt=time.perf_counter();mode,p=mode_tie(m.B);mode_sec=time.perf_counter()-mt;old_mode=m.B.mode()
 expected=Counter()
 for r in M['rows']:
  k=signature([F(int(n),int(d))for n,d in r['p']],r['exponents']);expected[k]+=r['weight']
 actual=Counter();stats=Counter();basecounts=Counter();baseall=0;complete_groups=0;worlds=0
 print(json.dumps(dict(kind='INIT',preflight_wall=priorwall,remaining=max(0.,deadline-time.perf_counter()),lines=len(lines),candidates=sum(len(x[-1])for x in lines),mode_sha=sha(mode),same_old_mode=mode==old_mode,mode_sec=mode_sec,mode_bits=p.numerator.bit_length()+p.denominator.bit_length())),flush=True)
 for g in z:
  # Atomic all worlds of one query, cap checked before new query.
  if time.perf_counter()>=deadline:break
  q=base64.b64decode(g['question']);e=exponent(m,q);w=tuple(1<<(x-min(e))for x in e)
  gi=[(L,U)for a,b,L,U,ds in lines];ok=True
  for j,r in enumerate(g['worlds']):
   T=base64.b64decode(r['table']);y=base64.b64decode(r['answer'])
   z0,I,key=process_row(m,q,T,y,e,w,v,mode,lines,stats);actual[key]+=1
   basecounts['worlds']+=1;basecounts['exact']+=z0;basecounts['original'if j==0 else'altered']+=z0;ok&=z0;worlds+=1
   for i,I0 in enumerate(I):
    update(C[i][0],i,I0);update(C[i][1 if j==0 else 2],i,I0)
    if I0 is None or gi[i]is None:gi[i]=None
    else:
     l=max(I0[0],gi[i][0]);u=min(I0[1],gi[i][1]);gi[i]=(l,u)if l<=u else None
  for i,I in enumerate(gi):update(groups[i],i,I)
  baseall+=ok;complete_groups+=1
  if complete_groups%max(1,len(z)//8)==0:print(json.dumps(dict(kind='PROGRESS',groups=complete_groups,worlds=worlds,baseline=basecounts['exact'],stats=dict(stats),wall=time.perf_counter()-st)),flush=True)
 finished=complete_groups==len(z)
 def accum(x):
  s=0;a=[]
  for v in x[:-1]:s+=v;a.append(s)
  return a
 candidates=[]
 for i,(a,b,L,U,ds)in enumerate(lines):
  A=[accum(c)for c in C[i]];W=accum(groups[i])
  for d in ds:
   t=list(v);t[a]-=d;t[b]+=d;j=d-L
   candidates.append(dict(a=a,b=b,delta=d,t=t,correct=A[0][j],original=A[1][j],altered=A[2][j],groups_all_correct=W[j]))
 candidates.sort(key=lambda r:(-r['correct'],-r['groups_all_correct'],r['a'],r['b'],r['delta']))
 cpout=None;best=None
 if finished:
  assert actual==expected,'target matrix mismatch'
  assert worlds==M['row_count']
  # No scalar tradeoff. Primary maximum complete outputs; among exact count
  # ties prefer more complete four-world groups, then canonical ticket edit.
  V=[x for x in candidates if x['correct']>basecounts['exact']]
  if V:
   best=V[0];t=tuple(best['t']);assert lik.sign(t)>=0
   gain=math.fsum(x.weight*(math.log(dot(x.a,t))-math.log(n)+math.log(d)-math.log(dot(x.b,t)))for x,(n,d)in zip(lik.T,lik.R))
   a,b=struct.unpack_from('<II',old,4);base=old[12:12+a];new=pack(base,wire(m.theta,t,m.P,m.noise,m.F));assert len(new)==len(old)
   u=load(new);assert tuple(u.k)==t and u.P==m.P and u.F==m.F and u.theta==m.theta and u.noise==m.noise
   (Path(__file__).parent/'decision_wmp.bin').write_bytes(new);cpout=dict(bytes=len(new),sha=sha(new),nll_gain_nats=gain,exact_nll_sign=lik.sign(t))
 result=dict(kind='DECISION',complete=finished,old_sha=sha(old),old_wire=len(old),base_mode_same=mode==old_mode,base_mode_sha=sha(mode),baseline=dict(basecounts),baseline_groups_all_correct=baseall,
  groups=complete_groups,total_groups=len(z),worlds=worlds,total_worlds=M['row_count'],matrix_exact_match=finished and actual==expected,
  candidates=candidates,best=best,cpout=cpout,best_feasible_correct=max([basecounts['exact']]+[x['correct']for x in candidates]),stats=dict(stats),preflight_wall=priorwall,
  decision_wall=time.perf_counter()-st,complete_marginal_wall=priorwall+time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  scope='FIXED existing FIT WMP library/lexical prior, all nonzero pair transfers, no global simplex optimum/heldout')
 (Path(__file__).parent/'decision_result.json').write_text(json.dumps(result));print(json.dumps({k:v for k,v in result.items()if k!='candidates'}),flush=True)
if __name__=='__main__':run(float(sys.argv[1]))

