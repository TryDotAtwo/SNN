"""One authorized existing-FIT likelihood profile, no reserve/test.
All source/donor families exact code-aware pointwise prefilter, then shared
wire-constrained tangent oracle. Nonempty exact NLL-feasible map still needs
actual full raw all-four MAP. No other training or donor feature changes.
"""
import sys,time,math,json,base64,struct,resource,hashlib,collections
from pathlib import Path
from fractions import Fraction as F
from likelihood_profile import Row,Profile
from robust_fit import (ROOT,HERE,CP,SOURCE,SHA,SRC,LIMIT,sha,dyad,log,
    prior_target,parts,candidate_nll,old_descriptor)
from robust_decode import load,pack,pack_replace,replace_output
from wmp_decision import exponent,mode_tie
from decision_bulk import coeff
from preflight import qcmp
from pretrain_architecture_value_map_20261231 import MapCodec,var
import numpy as np

def save(result):
 (HERE/'likelihood_profile_fit_result.json').write_text(json.dumps(result,indent=1,default=str))
def emit(kind,**d):
 # Aggregate only, no raw data/maps, avoid enormous exact fractions in logs.
 print(json.dumps(dict(kind=kind,**d),default=str),flush=True)
def compile_fit(M,t,deadline):
 st=time.perf_counter();raw=SOURCE.read_bytes();assert sha(raw)==SRC;J=json.loads(raw);Z=J['groups']if isinstance(J,dict)else J
 C={};W=[];groups=[];alpha=F(M.noise,256);beta=1-alpha;times=collections.Counter()
 for gi,g in enumerate(Z):
  if time.perf_counter()>=deadline:break
  q=base64.b64decode(g['question']);w=tuple(dyad(k)for k in exponent(M,q));world=[]
  for j,r in enumerate(g['worlds']):
   T=base64.b64decode(r['table']);y=base64.b64decode(r['answer']);ctx=(q,T)
   if ctx not in C:
    s=time.perf_counter();C[ctx]=M.world(q,T);times['world_s']+=time.perf_counter()-s
   G=C[ctx];assert len(G)==len(M.P)
   B=M.B.p(y);p=(B,)+tuple(beta*B+alpha*v.get(y,F(0))for v in G)
   ref=prior_target(p,w,t);world.append(len(W));W.append(dict(ctx=ctx,y=y,w=w,py=p,ref=ref,group=gi,j=j))
  assert len(world)==4;groups.append(world)
 return dict(worlds=W,groups=groups,contexts=C,complete=len(groups)==len(Z),wall=time.perf_counter()-st,times=dict(times))
def prior_parts(M,t,D0,d):
 a=F(M.noise,256);b=1-a;W=[]
 for q in D0['worlds']:
  w=q['w'];p=q['py'];D=sum(t[k]*w[k]for k in range(len(t))if k!=d)+t[d]
  W.append(((sum(t[k]*w[k]*p[k]for k in range(len(t))if k!=d)+t[d]*b*p[0])/D,F(t[d])*a/D))
 return W
def single_bytes(v,y):
 assert v!=y
 return 4+2*len(v)+len(var(len(y)))+len(y)
def make_profile(D0,parts,source,cap):
 st=time.perf_counter();R=[];cells0=0;mut=0
 for q,(bias,k) in zip(D0['worlds'],parts):
  g=D0['contexts'][q['ctx']][source];y=q['y'];cells0+=len(g)
  E={}
  for v,p in g.items():
   if v==y or single_bytes(v,y)<=cap:
    if p:
     E[v]=p*k;mut+=v!=y
  R.append(Row(q['ref'],bias,y,E))
 return Profile(R,cap,qcmp),dict(raw_cells=cells0,changed_cells=mut,build_s=time.perf_counter()-st)
def gain(P,p):
 return math.fsum(r.weight*log(a/r.reference)for r,a in zip(P.rows,p))
def get_old_mappings():
 path=HERE/'robust_operation_result.json';raw=path.read_bytes()
 assert sha(raw)=='109b5cd0d3b8c270b2a6462d8d7e15cb2ee2237b7f1c9458229e1d2b227bab6c'
 Z=json.loads(raw)
 old_neg={(x['source'],x['donor'])for x in Z['candidates']if x['nll']['sign']<0}
 return {(x['source'],x['donor']):{bytes.fromhex(v):bytes.fromhex(y)for v,y in x['mapping']}for x in Z['priced']if (x['source'],x['donor'])in old_neg}
def top(B,G,w,t,mode):
 # Input-only complete support: no target candidates, exact tie minimum.
 keys={mode}
 for g in G:keys.update(z for z,p in g.items()if p)
 keys=sorted(keys);ix={z:i for i,z in enumerate(keys)}
 den=math.lcm(*(x.denominator for x in w));weights=[x.numerator*(den//x.denominator)for x in w]
 Q,S=coeff([t],weights,255);C=Q[0];assert S and len(C)==len(G)+1
 lo=np.zeros(len(keys),np.int64);hi=np.zeros(len(keys),np.int64)
 def add(k,z,p):
  a,b=divmod(p.numerator*S,p.denominator);j=ix[z];lo[j]+=C[k]*a;hi[j]+=C[k]*(a+bool(b))
 for z in keys:add(0,z,B.p(z))
 for j,g in enumerate(G,1):
  if C[j]:
   for z,p in g.items():
    if p:add(j,z,p)
 assert np.all(lo>=0)and np.all(hi>=lo)
 a=max(lo);cand=[z for z,b in zip(keys,hi)if b>=a]
 def exact(z):return C[0]*B.p(z)+sum(c*g.get(z,F(0))for c,g in zip(C[1:],G)if c)
 return min(cand,key=lambda z:(-exact(z),z))
def candidate_map(M,t,D0,donor,source,mapping,new,deadline):
 st=time.perf_counter();count=collections.Counter();C=D0['contexts'];W=D0['worlds'];mode,_=mode_tie(M.B);done=0
 for G in D0['groups']:
  if time.perf_counter()>=deadline:break
  ok=True
  for i in G:
   q=W[i];H=list(C[q['ctx']]);H[donor-1]=replace_output(H[source],mapping)
   p=top(M.B,H,new[i][1],t,mode);v=p==q['y'];ok&=v;count['exact']+=v
  count['all_group']+=ok;done+=1
 return dict(complete=done==len(D0['groups']),groups=done,counts=dict(count),wall=time.perf_counter()-st)
def run(seconds):
 st=time.perf_counter();deadline=st+seconds;raw=CP.read_bytes();assert sha(raw)==SHA and len(raw)==LIMIT
 M=load(raw);assert M.noise==255;t=tuple(M.k);a,b=struct.unpack_from('<II',raw,4);base=raw[12:12+a];assert b==147
 D0=compile_fit(M,t,deadline);out=dict(scope='same authorized FIT only; no reserve, no test',compile={k:v for k,v in D0.items()if k not in('worlds','groups','contexts')},families=[],candidate=None,prior_cost_s=48.56467864700244)
 if not D0['complete']:
  out.update(status='source compile unresolved',wall=time.perf_counter()-st);save(out);return
 assert len(D0['groups'])==898 and len(D0['worlds'])==3592
 out['baseline_nll']=-math.fsum(log(q['ref'])for q in D0['worlds']);out['baseline_groups']=170;out['baseline_exact']=892
 emit('COMPILE',**out['compile'],nll=out['baseline_nll'],contexts=len(D0['contexts']))
 fee={j:len(old_descriptor(p))+2+sum(len(s.encode())+5 for s,k,_ in M.F if k==j)for j,p in enumerate(M.P,1)}
 donors={j:c-6 for j,c in fee.items()if c-6>=len(MapCodec.pack({b'':b'x'}))};assert donors=={1:35,3:8}
 src=[i for i,p in enumerate(M.P)if p[0]!='L'];assert len(src)==6
 prior=get_old_mappings();states=[];allparts={d:prior_parts(M,t,D0,d)for d in donors}
 for d,cap in donors.items():
  for s in src:
   if time.perf_counter()>=deadline:break
   P,meta=make_profile(D0,allparts[d],s,cap);meta.update(source=s,donor=d,cap=cap,cells=P.cells,rounds=[])
   out['families'].append(meta);p=P.vector({});sg=P.signs(p);meta.update(identity_sign=sg,identity_gain= gain(P,p))
   ideal,ip=P.oracle_ideal();meta.update(ideal_sign=ideal,ideal_gain=gain(P,ip))
   if ideal<0:
    meta['status']='certified infeasible, code-aware pointwise';emit('PREFILTER',**meta);continue
   # Prior known map (all positive-priced candidates had negative NLL).
   # It is only an initial legal vector, not a new fit or a new heldout.
   old=prior.get((s,d),{});m={}
   if old and len(MapCodec.pack(old))<=cap:
    q=P.vector(old)
    if P.signs(q,p)>0:p=q;m=old
   meta.update(initial_gain=gain(P,p),initial_wire=len(MapCodec.pack(m)))
   states.append(dict(P=P,p=p,m=m,meta=meta,scale=None,round=0))
   meta['status']='unresolved';emit('PREFILTER',**{k:v for k,v in meta.items()if k!='rounds'})
 if len(out['families'])<len(src)*len(donors):
  out.update(status='profile prefilter unresolved',wall=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save(out);return
 # A complete first-oracle round before additional calls, cheapest cell
 # count first; no expected-result fitting or arbitrary family identifiers.
 accepted=None
 while states and time.perf_counter()<deadline:
  states.sort(key=lambda a:(a['round'],a['P'].cells,a['meta']['cap'],a['meta']['source'],a['meta']['donor']))
  v=states.pop(0);P,p,meta=v['P'],v['p'],v['meta'];s=meta['source'];d=meta['donor']
  ro=P.oracle(p,scale=v['scale']);q=ro.pop('q');mp=ro.pop('mapping');u=ro['upper'];sg=P.signs(q);ug=P.bound(p,u);ps=P.signs(p)
  qg=gain(P,q);ag=gain(P,p);bound_gain=ag+P.N*log(u/P.N)
  h=dict(call=v['round']+1,wire=ro['wire'],q_sign=sg,q_gain=qg,upper_sign=ug,upper_gain=bound_gain,anchor_gain=ag,anchor_sign=ps,scale=ro['scale'],oracle_wall=ro['wall'],oracle_stats=ro['oracle_stats'])
  meta['rounds'].append(h);v['round']+=1
  if ug<0:
   meta['status']='certified infeasible, wire-convex-hull'
  elif sg>=0 and mp:
   cp=pack(base,pack_replace(M,d,M.P[s],mp));assert len(cp)<=LIMIT
   # This verifies the affine target law against the actual WMP2 full coefficients.
   N,new=candidate_nll(M,t,D0,d,s,mp);assert N['sign']==sg and tuple(prior_target(x,y,t)for x,y in new)==q
   h['actual_nll']=N;h['cp_sha']=sha(cp);h['cp_len']=len(cp)
   if time.perf_counter()<deadline:
    X=candidate_map(M,t,D0,d,s,mp,new,deadline);h['decision']=X
    if X['complete']and X['counts']['all_group']>170:
     accepted=h;out['candidate']=dict(source=s,donor=d,**h);(HERE/'likelihood_profile_wmp2.bin').write_bytes(cp);meta['status']='paid robust improvement'
    else:meta['status']='NLL-feasible deterministic map; no certified robust improvement'
   else:meta['status']='NLL-feasible deterministic map; decision unresolved at cap'
  elif ps>=0 or sg>=0:
   meta['status']='NLL feasible identity or convex relaxation only'
  else:
   step=P.short_step(p,q,ro['derivative_lower'])
   if step is None:
    v['scale']=2*ro['scale'];h['action']='refine outward scale'
   else:
    v['p'],gamma,_=step;v['scale']=None;h['step']=str(gamma)
   states.append(v);meta['status']='unresolved'
  emit('ORACLE',source=s,donor=d,status=meta['status'],**h,wall=time.perf_counter()-st)
  if accepted:break
  # Preserve completed aggregate after each atomic oracle (no recompute).
  out['wall']=time.perf_counter()-st;save(out)
 out['status']='paid robust improvement'if accepted else'profile closed; see certified vs unresolved family states'
 out['wall']=time.perf_counter()-st;out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 save(out);emit('FINAL',status=out['status'],counts=dict(collections.Counter(x['status']for x in out['families'])),wall=out['wall'],peak_rss_kib=out['peak_rss_kib'])
if __name__=='__main__':run(float(sys.argv[1]))
