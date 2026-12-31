"""Counterfactual ambiguity audit of the *fixed retained* GSM arithmetic reference choices. FIT IDs from frozen QP1 only. No router fitting/predictions, no external/development labels. All arithmetic exact Fraction, elementary operations on loop-free reported programs only. Surface probes are NOT claims about validity of rewritten natural-language problems."""
import gzip,hashlib,json,itertools,sys,time,math,resource
from fractions import Fraction as F
from collections import defaultdict,Counter
from gsm_raw_arithmetic import LEX
from gsm_question_route import Planner,split,canon,code
CP='ffbf09fb797c2f956514e821f505344ec6aa25ffcf86b0101e60a2b999fd15d8'
TRACE='2f0a7c8e6e3755bb6689528956f6205cb5552bc39811db209cb8a3d564a81e80'
def sha(b):return hashlib.sha256(b).hexdigest()
def op(i,a,b):
 if i==0:return a+b
 if i==1:return a-b
 if i==2:return b-a
 if i==3:return a*b
 if i==4:return a/b if b else None
 if i==5:return b/a if a else None
 raise ValueError(i)
def expr(sh,vals):
 if isinstance(sh,int):return vals[sh]
 i,a,b=sh;x=expr(a,vals);y=expr(b,vals)
 return None if x is None or y is None else op(i,x,y)
def val(r,qs,prev):
 t,v=r
 return qs[v] if t=='q' else (prev[v] if t=='r' else F(v))
def one(P,qs,assignment):
 st=[]
 for (sh,rows),a in zip(P[1],assignment):
  assert len(a)==len(rows) and all(v in opts for v,opts in zip(a,rows))
  z=expr(sh,[val(r,qs,st) for r in a])
  if z is None:return None
  st.append(z)
 return st[-1]
def outcomes(P,qs):
 # At a fixed counterfactual input two partial executions with the same vector
 # of numeric results have identical surviving choices and futures. Keep one
 # actual consistent assignment per vector (not a tensor product of marginal states).
 st={():()};bad=False;maxstates=1;steps=0
 for sh,ls in P[1]:
  nxt={}
  for previous,proof in st.items():
   domains=[]
   for refs in ls:
    unique={}
    for rr in refs:unique.setdefault(val(rr,qs,previous),rr)
    domains.append(unique.items())
   for combo in itertools.product(*domains):
    steps+=1;q=expr(sh,[v for v,r in combo])
    if q is None:bad=True;continue
    state=previous+(q,)
    if state not in nxt:nxt[state]=proof+(tuple(r for v,r in combo),)
  st=nxt;maxstates=max(maxstates,len(st))
 results={}
 for pre,a in st.items():results.setdefault(pre[-1],a)
 return results,bad,maxstates,steps
def fmt(x,b):
 p=b.split(b'.');left=len(p[0]);frac=len(p[1]) if len(p)>1 else 0;den=10**frac
 if x<0 or (x*den).denominator!=1:return None
 n=int(x*den);whole=n//den
 # Preserve width and (for originally not zero-padded) natural-width spelling.
 if len(str(whole))>left:return None
 if not (len(p[0])>1 and p[0][0]==48) and len(str(whole))!=left:return None
 a=str(whole).zfill(left);return (a+('.'+str(n%den).zfill(frac) if frac else '')).encode()
def probes(qraw,qs,mode):
 texts=[m.group() for m in LEX.finditer(qraw)];assert len(texts)==len(qs)
 def unit(b):return F(1,10**(len(b.split(b'.')[1]) if b'.' in b else 0))
 groups=([i] for i in range(len(qs))) if mode=='one_slot' else ([j for j,x in enumerate(qs) if x==v] for v in dict.fromkeys(qs))
 for ix in groups:
  u=max(unit(texts[i]) for i in ix)
  for d in (-u,u):
   values=list(qs);ok=True
   for i in ix:
    y=qs[i]+d;s=fmt(y,texts[i]);ok&=s is not None
    if s is not None:assert F(s.decode())==y
    values[i]=y
   if ok:yield tuple(values),tuple(ix),d
def concrete(P,qs,cf,orig,outs):
 # Witness must produce the common factual output under each complete assignment.
 # Reuses same program assignments after changing only specified question values.
 pairs=sorted(outs.items());a,x=pairs[0];b,y=pairs[-1]
 assert a!=b and one(P,cf,x)==a and one(P,cf,y)==b and one(P,qs,x)==one(P,qs,y)==orig
 return x,y,a,b
def audit_case(P,qs,qraw,store,expected=None):
 base,invalid,ms,cost=outcomes(P,qs);assert not invalid and len(base)==1
 original=next(iter(base));assert expected is None or original==F(expected)
 ambiguous=any(len(r)>1 for _,ls in P[1] for r in ls)
 store['cases']+=1;store['syntactic_tie']+=ambiguous;store['syntactically_single']+=not ambiguous
 if not ambiguous:return
 targets=list(P[1]);cache={};sets={}
 for mode in ('one_slot','equal_value_group'):
  probes_=list(probes(qraw,qs,mode));store[mode+'_cases_with_probe']+=bool(probes_);store[mode+'_eligible_interventions']+=len(probes_)
  anydiff=False;integer=False;undefined=False
  for cf,ix,d in probes_:
   if cf not in cache:cache[cf]=outcomes(P,cf)
   out,fail,n,steps=cache[cf];store[mode+'_max_states']=max(store[mode+'_max_states'],n);store[mode+'_evaluated_probes']+=1
   if not out or fail:undefined=True
   if len(out)<2:continue
   a,b,ra,rb=concrete(P,qs,cf,original,out);anydiff=True
   good={k:v for k,v in out.items() if k.denominator==1 and k>=0}
   if len(good)>=2:
    a,b,ra,rb=concrete(P,qs,cf,original,good);integer=True
    # Minimal proof, not the question text/id or copyrighted record.
    w=dict(qs=list(map(str,qs)),edited_positions=list(ix),increment=str(d),factual=str(original),two_values=[str(ra),str(rb)],program=P,assignments=[a,b])
    if not store.get(mode+'_example') or len(json.dumps(w))<len(json.dumps(store[mode+'_example'])):store[mode+'_example']=w
    break # existential predicate witnessed; no distribution over interventions claimed
  store[mode+'_finite_divergence']+=anydiff;store[mode+'_two_nonnegative_integer_results']+=integer;store[mode+'_undefined_encountered_lower_bound']+=undefined
def run(cpfile,tracefile):
 tic=time.perf_counter();raw=open(cpfile,'rb').read();tr=open(tracefile,'rb').read();assert sha(raw)==CP and sha(tr)==TRACE
 A=Planner.unpack(raw);donor={r[0]:(r[4],r[3]) for r in A.rows if r[4]>=0}
 # Check actual stored donor membership BEFORE any numerical row/answer access.
 pre=defaultdict(list)
 for d in json.loads(gzip.decompress(tr)):
  ident=d['doc']
  if ident not in donor:continue
  q=d['q'].encode();assert split(q)!=0
  if d['nodes'] is None or d['y']!=donor[ident][1]:continue # already frozen training target, never dev
  qs=tuple(map(F,d['qv']));P=canon(d);pre[ident].append((P,q,qs))
 assert set(pre)==set(donor)
 A0,A1=defaultdict(int),defaultdict(int);c=Counter();trans=Counter();banks=defaultdict(int)
 for ident,rows in pre.items():
  # Root's identical deterministic shortest-code candidate among accepted originals.
  P,q,qs=min(rows,key=lambda z:(len(code(z[0])),code(z[0])))
  b,_=donor[ident];Q=A.bank[b];banks[b]+=1
  if P==Q:c['individual_equals_merged']+=1
  flags=[]
  for name,mem,T in [('individual',P,A0),('frozen_merged',Q,A1)]:
   v=T['one_slot_finite_divergence'];u=T['equal_value_group_finite_divergence'];audit_case(mem,qs,q,T,donor[ident][1])
   flags.extend([T['one_slot_finite_divergence']>v,T['equal_value_group_finite_divergence']>u])
  for jj,mode in enumerate(('one_slot','equal_value_group')):trans[mode+':'+str(tuple((flags[jj],flags[jj+2])))]+=1
 return dict(cp_sha=CP,trace_sha=TRACE,fit_rows=len(A.rows),with_stored_program=len(donor),bank_entries=len(A.bank),donor_program_bank_used=len(banks),both=dict(c),individual=dict(A0),merged=dict(A1),paired_transition=dict(trans),seconds=time.perf_counter()-tic,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(*sys.argv[1:]),separators=(',',':')))
