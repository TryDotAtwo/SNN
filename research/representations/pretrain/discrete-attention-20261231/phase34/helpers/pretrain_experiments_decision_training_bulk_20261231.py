"""Exact bulk output-decision compiler, continuation of prior atomic FIT groups.
Positive integer bounds, consumer target-correctness only; exact Fraction
fallback on interval ambiguity. No old groups repeated, no reserve access.
"""
import sys,json,time,math,struct,hashlib,collections,base64,resource
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from decision import *
from preflight import ROOT,matrix,qcmp
from wmp_decision import mode_tie,exponent,signature,sha,load,pack,wire
MAX=(1<<63)-1
def coeff(tickets,w,noise):
 Q=[]
 for t in tickets:
  a=[int(x)*int(y)for x,y in zip(t,w)]
  Q.append([256*a[0]+(256-noise)*sum(a[1:])]+[noise*x for x in a[1:]])
 peak=max(map(sum,Q));assert peak>0
 # Largest power of two satisfying exact signed int64 dot bound.
 S=1<<((MAX//peak).bit_length()-1)if peak<=MAX else 0
 return Q,S
def exact_target(h,G,y,c,keys):
 def p(z):return c[0]*h[z]+sum(v*g.get(z,F(0))for v,g in zip(c[1:],G)if v)
 a=p(y)
 for z in keys:
  if z==y:continue
  b=p(z)
  if b>a or (b==a and z<y):return False
 return True
def bulk(h,G,y,keys,Q,S,stats):
 K=len(Q[0]);assert len(G)==K-1 and y in keys
 # keys sorted by exact deployment bytes tie order.
 keys=sorted(keys);N=len(keys);index={s:i for i,s in enumerate(keys)};iy=index[y]
 if not S:
  stats['bigint_full_rows']+=1
  return np.array([exact_target(h,G,y,c,keys)for c in Q],bool)
 lo=np.zeros((N,K),np.int64);hi=np.zeros((N,K),np.int64)
 def fill(i,j,p):
  q,r=divmod(p.numerator*S,p.denominator);assert 0<=q<=S
  lo[i,j]=q;hi[i,j]=q+bool(r)
 for z,i in index.items():fill(i,0,h[z])
 for j,g in enumerate(G,1):
  for z,p in g.items():
   if p:fill(index[z],j,p)
 C=np.asarray(Q,np.int64);assert max(map(sum,Q))*S<=MAX
 L=C@lo.T;U=C@hi.T;assert np.all(L>=0)and np.all(U>=L)
 a=L[:,iy];b=U[:,iy];n=len(Q)
 earlierU=U[:,:iy].max(axis=1)if iy else np.full(n,-1,np.int64)
 laterU=U[:,iy+1:].max(axis=1)if iy+1<N else np.full(n,-1,np.int64)
 earlierL=L[:,:iy].max(axis=1)if iy else np.full(n,-1,np.int64)
 laterL=L[:,iy+1:].max(axis=1)if iy+1<N else np.full(n,-1,np.int64)
 win=(a>earlierU)&(a>=laterU);lose=(b<=earlierL)|(b<laterL);assert not np.any(win&lose)
 ambiguous=np.flatnonzero(~(win|lose));out=win.copy()
 stats['matrix_cells']+=L.size;stats['matrix_component_cells']+=N*K;stats['certified_win']+=int(win.sum());stats['certified_loss']+=int(lose.sum())
 stats['ambiguous_candidates']+=len(ambiguous);stats['min_scale_bits']=min(stats.get('min_scale_bits',S.bit_length()-1),S.bit_length()-1)
 for i in ambiguous:
  # Only contenders whose certified upper can still win target.
  K2=[z for j,z in enumerate(keys)if j!=iy and (U[i,j]>=a[i]if j<iy else U[i,j]>a[i])]
  assert K2;stats['exact_contenders']+=len(K2)
  out[i]=exact_target(h,G,y,Q[i],K2)
 return out
def run(seconds):
 st=time.perf_counter();deadline=st+seconds;HERE=Path(__file__).parent
 oldres=json.load(open(HERE/'decision_result.json'));assert not oldres['complete']and oldres['cpout']is None
 P=json.load(open(HERE/'preflight.json'));assert P['complete'];lik,M=matrix();old=(ROOT/'squall_multiworld_independent_refined_full.bin').read_bytes();assert sha(old)==oldres['old_sha']
 m=load(old);v=tuple(M['incumbent']);assert tuple(m.k)==v and 0<m.noise<256
 path=ROOT/'critic_squall_bulk_result.json.fit.json';assert sha(path.read_bytes())==M['exact_source_sha']
 Z=json.loads(path.read_text());Z=Z['groups']if isinstance(Z,dict)else Z
 start=oldres['groups'];assert sum(len(g['worlds'])for g in Z[:start])==oldres['worlds']
 C=oldres['candidates'];t=[v]+[tuple(c['t'])for c in C]
 assert len(t)==P['exact_feasible']+1 and len(set(t))==len(t)
 base=oldres['baseline'];counts=np.asarray([[base['exact'],base['original'],base['altered'],oldres['baseline_groups_all_correct']]]+[[c[k]for k in ('correct','original','altered','groups_all_correct')]for c in C],np.int64)
 M0=Counter()
 for r in M['rows']:M0[signature([F(int(n),int(d))for n,d in r['p']],r['exponents'])]+=r['weight']
 obs=Counter();mode,p=mode_tie(m.B);assert sha(mode)==oldres['base_mode_sha'];cache={};stats=Counter();worlds=oldres['worlds'];done=start
 print(json.dumps(dict(kind='CONTINUE',start_groups=start,start_worlds=worlds,candidates=len(t),old_total_wall=oldres['complete_marginal_wall'],partial_candidate_sha=sha((HERE/'decision_result.json').read_bytes()))),flush=True)
 for g in Z[start:]:
  if time.perf_counter()>=deadline:break
  q=base64.b64decode(g['question']);e=exponent(m,q);w=tuple(1<<(x-min(e))for x in e)
  if w not in cache:cache[w]=coeff(t,w,m.noise)
  A,S=cache[w];allgood=np.ones(len(t),bool)
  for j,r in enumerate(g['worlds']):
   T=base64.b64decode(r['table']);y=base64.b64decode(r['answer']);a=time.perf_counter();G=m.world(q,T);stats['world_sec']+=time.perf_counter()-a
   B=m.B;by=B.p(y);alpha=F(m.noise,256);p=[by]+[(1-alpha)*by+alpha*g.get(y,F(0))for g in G];obs[signature(p,e)]+=1
   keys={mode,y}
   for g0 in G:keys.update(z for z,n in g0.items()if n)
   a=time.perf_counter()
   if y!=mode and all(not g0.get(y,0)for g0 in G):win=np.zeros(len(t),bool);stats['unsupported_target_rows']+=1
   else:
    H={z:B.p(z)for z in keys};win=bulk(H,G,y,keys,A,S,stats)
   stats['margin_sec']+=time.perf_counter()-a;stats['output_candidates']+=len(keys)
   counts[:,0]+=win;counts[:,1 if j==0 else 2]+=win;allgood&=win;worlds+=1
  counts[:,3]+=allgood;done+=1
  if(done-start)%max(1,(len(Z)-start)//4)==0:print(json.dumps(dict(kind='PROGRESS',groups=done,worlds=worlds,baseline=int(counts[0,0]),best=int(counts[:,0].max()),stats=dict(stats),wall=time.perf_counter()-st)),flush=True)
 finished=done==len(Z);assert all(n<=M0[k]for k,n in obs.items())
 for c,r in zip(C,counts[1:]):
  for k,x in zip(('correct','original','altered','groups_all_correct'),r):c[k]=int(x)
 C.sort(key=lambda r:(-r['correct'],-r['groups_all_correct'],r['a'],r['b'],r['delta']))
 result=dict(kind='CONTINUATION',complete=finished,prior_groups=start,new_groups=done-start,groups=done,total_groups=len(Z),worlds=worlds,
  old_wire=len(old),old_sha=sha(old),baseline=dict(worlds=worlds,exact=int(counts[0,0]),original=int(counts[0,1]),altered=int(counts[0,2])),
  baseline_groups_all_correct=int(counts[0,3]),candidate_counts=C,target_matrix_remaining_subset_match=True,
  previous_partial_target_signatures_not_saved=True,full_new_target_matrix_match_not_claimed=True,stats=dict(stats),lex_weight_signatures=len(cache),prior_wall=oldres['complete_marginal_wall'],
  continuation_wall=time.perf_counter()-st,total_marginal_wall=oldres['complete_marginal_wall']+time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  scope='exact full union of all NLL-nondegrading pair transfers if all groups completed; no global simplex optimum; no heldout')
 if finished:
  assert worlds==M['row_count'] and counts[0,0]==784
  best=C[0]
  if best['correct']>counts[0,0]:
   t1=tuple(best['t']);sg=lik.sign(t1);assert sg>=0
   gain=math.fsum(x.weight*(math.log(dot(x.a,t1))-math.log(n)+math.log(d)-math.log(dot(x.b,t1)))for x,(n,d)in zip(lik.T,lik.R))
   a,b=struct.unpack_from('<II',old,4);base=old[12:12+a];new=pack(base,wire(m.theta,t1,m.P,m.noise,m.F));assert len(new)==len(old)
   u=load(new);assert tuple(u.k)==t1 and u.P==m.P and u.F==m.F and u.theta==m.theta and u.noise==m.noise
   (HERE/'decision_wmp.bin').write_bytes(new);result['best']=best;result['cpout']=dict(bytes=len(new),sha=sha(new),nll_gain_nats=gain,exact_nll_sign=sg)
  else:result['best']=None;result['cpout']=None
  result['exact_best_pair_correct']=max(int(counts[0,0]),C[0]['correct'])
 result['continuation_wall']=time.perf_counter()-st;result['total_marginal_wall']=oldres['complete_marginal_wall']+result['continuation_wall']
 (HERE/'continuation_result.json').write_text(json.dumps(result));print(json.dumps({k:v for k,v in result.items()if k!='candidate_counts'}),flush=True)
if __name__=='__main__':run(float(sys.argv[1]))

