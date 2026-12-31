"""Generic output equivalence of this *specific* finite collection of observed elementary arithmetic traces, not equivalence on domain of undefined operations or on natural-language units. Uses a standard SymPy rational-function field, not a new symbolic solver."""
import math,json,gzip,sys,time,hashlib,resource,itertools
from fractions import Fraction as F
from functools import lru_cache
from collections import defaultdict,Counter
from sympy.polys.fields import field
from sympy import QQ
from pretrain_question_binding_ambiguity import CP,TRACE,sha,Planner,split,canon,code,probes,outcomes,one,expr
def pattern(q,mode):
 if mode=='one_slot':return tuple(range(len(q)))
 d={};return tuple(d.setdefault(x,len(d)) for x in q)
@lru_cache(None)
def ff(n):
 f,*v=field(','.join('A'+str(i) for i in range(max(1,n))),QQ);return f,v
@lru_cache(None)
def symbolic(P,pat):
 n=max(pat,default=-1)+1;K,xx=ff(n);qs=[xx[j] for j in pat];nodes=P[1]
 # After each node retain only intermediate indices used in a future leaf;
 # all current final values kept at the last step.
 live=[set() for _ in nodes];used=set()
 for j in reversed(range(len(nodes))):
  live[j]=tuple(sorted(used|({j} if j==len(nodes)-1 else set())))
  for dom in nodes[j][1]:
   for t,k in dom:
    if t=='r':used.add(k)
  used.discard(j)
 proof={():()};prev=();peak=1;operations=0
 for j,(shape,ls) in enumerate(nodes):
  nxt={}
  for st,pr in proof.items():
   memo=dict(zip(prev,st));choices=[]
   for dom in ls:
    u={}
    for ref in dom:
     t,k=ref;v=qs[k] if t=='q' else (memo[k] if t=='r' else K(F(k)))
     u.setdefault(v,ref)
    choices.append(u.items())
   for item in itertools.product(*choices):
    operations+=1;v=expr(shape,[x for x,r in item])
    if v is None:raise AssertionError('branch generically undefined yet was defined at factual fit vector')
    memo[j]=v;state=tuple(memo[k] for k in live[j])
    if state not in nxt:nxt[state]=pr+(tuple(r for x,r in item),)
    if j+1==len(nodes) and len(nxt)>1:
     (u,a),(w,b)=list(nxt.items())[:2]
     return (a,b,str(u[0]),str(w[0])),peak,operations
  proof=nxt;prev=live[j];peak=max(peak,len(nxt))
 assert len(proof)==1
 return None,peak,operations
def eligible(P):
 return any(len(rr)>1 for sh,ls in P[1] for rr in ls)
def paired(cf,qs,d1,d2):
 x=tuple(x+y-z for x,y,z in zip(d1,d2,qs));return x
def local_diff(P,qs,q,mode):
 probes_=list(probes(q,qs,mode))
 for cf,ix,d in probes_:
  out,_,_,_=outcomes(P,cf)
  if len(out)>1:return True,probes_
 return False,probes_
def generic(P,qs,q,mode,T,witness_cache):
 T['cases']+=1
 if not eligible(P):T['generic_same_easy_unique']+=1;return False
 local,ps=local_diff(P,qs,q,mode)
 if local:T['local_witness']+=1;T['generic_different']+=1;return True
 # A mere computation at chosen integer inputs can certify discrepancy but
 # never equality. Actual field fallback if not immediately separable.
 pat=pattern(qs,mode);seq=tuple(F(i+1) for i in pat)
 z,failed,n,op=outcomes(P,seq)
 if len(z)>1:two=list(z.items())[:2];proof=two[0][1],two[1][1];T['extra_immediate_integer_separators']+=1;forms=None
 else:
  R,peak,c=symbolic(P,pat);T['symbolic_cases']+=1;T['peak_states']=max(T['peak_states'],peak);T['symbolic_state_steps']+=c
  if R is None:T['generic_same_field_proven']+=1;return False
  proof=R[:2];forms=R[2:];T['extra_field_separators']+=1
 T['generic_different']+=1;a,b=proof;orig=one(P,qs,a);assert orig is not None and orig==one(P,qs,b)
 # Search positive finite two-coordinate data-shaped witnesses; choose only
 # disjoint slot sets so both independent one-unit edits stay representable.
 found=False;ex=None
 for (c1,i,u),(c2,j,v) in itertools.combinations(ps,2):
  if set(i)&set(j):continue
  cf=tuple(x+y-z for x,y,z in zip(c1,c2,qs));lo=one(P,cf,a);hi=one(P,cf,b)
  if lo is not None and hi is not None and lo!=hi:
   found=True;ex=(cf,lo,hi);break
 if found:T['extra_two_locally_admissible_edits_witness']+=1
 # A symbolic proof may describe generic disagreement outside the input's
 # lexical grid; never claim semantic validity or same-width from that alone.
 if ex is None:
  for k in range(1,1+max(3,len(pat))):
   cf=tuple(F((i+1)**k+k-1) for i in pat)
   lo=one(P,cf,a);hi=one(P,cf,b)
   if lo is not None and hi is not None and lo!=hi:ex=(cf,lo,hi);break
 if ex is not None:
  T['extra_concrete_finite_witness']+=1
  exdict=dict(factual_inputs=list(map(str,qs)),factual_result=str(orig),counterfactual_inputs=list(map(str,ex[0])),different=[str(ex[1]),str(ex[2])],two_same_width_edits=bool(found),assignments=[a,b],program=P)
  if 'e' not in witness_cache or len(json.dumps(exdict))<len(json.dumps(witness_cache['e'])):witness_cache['e']=exdict
 else:assert forms is not None
 return True
def run(cpfile,tracefile):
 start=time.perf_counter();c=open(cpfile,'rb').read();t=open(tracefile,'rb').read();assert sha(c)==CP and sha(t)==TRACE
 A=Planner.unpack(c);rows={r[0]:(r[4],r[3]) for r in A.rows if r[4]>=0};seen=set();stats={m:Counter() for m in ('one_slot','equal_value_group')};eg={m:{} for m in stats}
 for d in json.loads(gzip.decompress(t)):
  ident=d['doc']
  if ident not in rows or ident in seen:continue
  q=d['q'].encode();assert split(q)!=0
  qs=tuple(map(F,d['qv']));bi,y=rows[ident];P=A.bank[bi];seen.add(ident)
  orig,failed,_,_=outcomes(P,qs);assert not failed and set(orig)=={F(y)}
  for mode,T in stats.items():generic(P,qs,q,mode,T,eg[mode])
 assert len(seen)==len(rows)
 return dict(fit_donors=len(seen),qp1_sha=CP,trace_sha=TRACE,stats=stats,examples=eg,field_cache_summaries=str(symbolic.cache_info()),seconds=time.perf_counter()-start,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(*sys.argv[1:]),separators=(',',':')))
