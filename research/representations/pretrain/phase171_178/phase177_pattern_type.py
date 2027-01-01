"""General portable finite byte-pattern public type program.
A pattern is a reusable source observable rule, not occurrence ID. Both
literal base provider and explicit pattern fallback remain proper on all
raw histories. Candidate support aliases are source-only, unseen distinct.
"""
from pathlib import Path
from collections import defaultdict,Counter
from dataclasses import dataclass
from raw_lexical_odds import read_frames,put,get
from raw_typed_answer import Model,Bare,AnswerStats,AnswerRow,build_trace
from raw_typed_grammar import VALUE,OP,REL,Scheme
from typed_confidence_bank import Bank,LiteralTypes
from phase165_joint_raw_grammar import blob,readblob
from phase171_joint_answer_train import read_joint,joint
from rta_all_use import Epoch,Edit,merge_edit
from predictive_state_operations import Work,Refused,ticks
import sys,json,time,resource

@dataclass(frozen=True)
class Rule:
 kind:int
 pattern:bytes
 value:int
 def __post_init__(self):
  if self.kind not in (0,1,2,3)or not self.pattern or self.value<0:raise ValueError('actual nonempty type pattern')
 def match(self,w):return w==self.pattern if self.kind==0 else w.startswith(self.pattern)if self.kind==1 else w.endswith(self.pattern)if self.kind==2 else self.pattern in w
 def wire(self):return bytes((self.kind,))+blob(self.pattern)+put(self.value)
 @classmethod
 def read(cls,z,p):
  k=z[p];w,p=readblob(z,p+1);v,p=get(z,p);return cls(k,w,v),p

def visible(w,sort,scheme):
 if sort==VALUE and scheme.value_mode==0:
  if w[:1]!=b'\0':raise ValueError('actual raw capture wrapper')
  v,p=readblob(w,1);assert p==len(w);return v
 return w

class PatternTypes(LiteralTypes):
 def __init__(self,base,sort,scheme,rules):
  super().__init__(base.K,base.default,base.rows);self.base=base;self.sort=sort;self.scheme=scheme;self.rules=tuple(rules)
  if any(r.value>=base.K for r in self.rules):raise ValueError('actual type pattern carrier')
 def type(self,w):
  v=visible(w,self.sort,self.scheme)
  for r in self.rules:
   if r.match(v):return r.value
  return self.base.type(w)

class PatternModel:
 def __init__(self,base,P=(),Q=()):
  if not isinstance(base,Model):raise ValueError('actual active typed base')
  self.base=base;self.P=tuple(P);self.Q=tuple(Q);S=base.scheme;self.scheme=S;self.answers=base.answers
  V=PatternTypes(base.value_types,VALUE,S,self.P);O=PatternTypes(base.op_types,OP,S,self.Q)
  self.executor=Model(S,V,O,base.effects,base.esigs,base.answers,base.default,base.readouts)
 def wire(self):return b'RTP1'+blob(self.base.wire())+put(len(self.P))+b''.join(r.wire()for r in self.P)+put(len(self.Q))+b''.join(r.wire()for r in self.Q)
 @classmethod
 def read(cls,z):
  if z[:4]!=b'RTP1':raise ValueError('actual pattern program')
  w,p=readblob(z,4);M=Model.read(w);A=[]
  for _ in range(2):
   n,p=get(z,p);R=[]
   for _ in range(n):r,p=Rule.read(z,p);R.append(r)
   A.append(tuple(R))
  x=cls(M,*A);assert p==len(z)and x.wire()==z;return x
 def row(self,s,q,W=None):return self.executor.row(s,q,W)

def expand(M):
 K=tuple(max(2,k)for k in M.effects.K);V=LiteralTypes(K[VALUE],M.value_types.default,M.value_types.rows);O=LiteralTypes(K[OP],M.op_types.default,M.op_types.rows);B=Bank(K,M.effects.I,M.effects.rows)
 return Model(M.scheme,V,O,B,M.esigs,M.answers,M.default,M.readouts)

def proposals(T,S,sort,cp_limit,W):
 # All actual substrings/prefixes/suffixes that fit optimistic whole-code
 # allowance. Same support keep shortest actual wire (unseen distinction
 # remains unresolved). No answer/frequency cutoff.
 I=[(i,visible(a.observable,sort,S))for i,a in enumerate(T.atoms)if not a.anonymous and a.sort==sort];D={};count=0
 for i,w in I:
  b=1<<i;A=set()
  for l in range(1,min(len(w),cp_limit)+1):
   A.add((1,w[:l]));A.add((2,w[-l:]));
   for j in range(len(w)-l+1):A.add((3,w[j:j+l]))
  A.add((0,w))
  for k,p in A:
   if not p:continue
   r=Rule(k,p,1)
   if len(r.wire())>cp_limit:continue
   D[k,p]=D.get((k,p),0)|b;count+=1
  W.charge(len(A)+1,len(D),'actual byte pattern inventory')
 B={}
 for (k,p),mask in D.items():
  r=Rule(k,p,1);q=B.get(mask)
  if q is None or (len(r.wire()),r.wire())<(len(q.wire()),q.wire()):B[mask]=r
 return B,dict(atoms=len(I),actual_literals=len(D),support_aliases=len(B),occurrence_offers=count)

def ids(mask):
 while mask:i=(mask&-mask).bit_length()-1;yield i;mask&=mask-1

def verify_pattern(M,X,bits,W):
 M=PatternModel.read(M.wire());a=b=hit=0
 for s,q,y in X:
  r=M.row(s,q,W);l,h=ticks(r.prob(M.answers,y),bits);a+=l;b+=h;hit+=r.map(M.answers)==y;W.charge(1,kind='actual independent pattern answer replay')
 return (a,b),hit

def run(inp,ans,seedpath,sec,records):
 t=time.perf_counter();end=t+sec;I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));P,gate,G,M0=read_joint(Path(seedpath).read_bytes());bits=(len(X)*128).bit_length()+1;scale=1<<bits;A=M0.answers;H=AnswerStats(tuple(sorted(Counter(Y).items())),bits);B=Bare(A,AnswerRow.counts(H,A));base=joint(P,gate,G,B.wire());b0=H.score(B.default,A);baseline=(b0[0]-8*len(base)*scale,b0[1]-8*len(base)*scale);seed=expand(M0);W=Work(sys.maxsize,records,sec);T,AA,report=build_trace(X,seed.scheme,W,bits,records);E=Epoch(T,seed.scheme,seed.effects.K,A,bits,W,records,seed);base_cp=joint(P,gate,G,M0.wire());# source score of actual old model rather than refit
 from raw_typed_answer import verify
 old=verify(M0,X,bits,W);inc=old['raw'][1]-8*len(base_cp)*scale;best=None;stat=Counter();reports=[];complete=True;reason=None;prefix=b'JXA1'+blob(P)+put(gate[0])+put(gate[1])+b'\3';physical=(-baseline[0])//(8*scale);cp_limit=max(0,physical-len(prefix)-len(seed.scheme.G.wire()))
 try:
  E.compile_support();Q=[]
  for sort in (VALUE,OP):
   D,R=proposals(T,seed.scheme,sort,cp_limit,W);reports.append(R)
   for mask,r in D.items():
    J=Edit(tuple((i,r.value)for i in ids(mask)),());support=E.support(J);U=E.support_upper(support);Q.append((U-8*len(r.wire())*scale,sort,r,J));W.charge(1,len(Q),'actual public support proposal')
  Q.sort(key=lambda x:(-x[0],x[1],x[2].wire()))
  for p,sort,r,J in Q:
   stat['offered']+=1;D=E.trial(J);stat['dirty_effects']+=D.dirty_effects;stat['changed_calls']+=D.changed_calls
   # Actual source pattern edit may expose new operation routes; one
   # linked replacement in each newly reached typed table cell offered.
   offers=[J];K=set(D.ekeys.values())-set(E.cells)
   for k in sorted(K,key=repr):
    for v in range(1,E.K[REL]):offers.append(merge_edit(J,effect=(k,v)))
   for Z in offers:
    D=E.trial(Z)if Z!=J else D;stat['linked']+=int(Z!=J);c=E.wire(D);m=Model.read(c)
    if isinstance(m,Bare):continue
    # Keep original actual public providers; the pattern, not literal
    # per-occurrence table, realizes the linked source assignment.
    U=Model(m.scheme,seed.value_types,seed.op_types,m.effects,m.esigs,A,m.default,m.readouts);M=PatternModel(U,(r,)if sort==VALUE else (), (r,)if sort==OP else ());z=prefix+blob(M.wire());fee=8*len(z)*scale;stat['priced']+=1
    if D.raw[0]-fee<=max(inc,best[0]if best else inc):continue
    a,h=verify_pattern(M,X,bits,W);assert max(a[0],D.raw[0])<=min(a[1],D.raw[1]);l=a[0]-fee;u=a[1]-fee;stat['replayed']+=1
    if l>max(inc,best[0]if best else inc):best=(l,u,z,h,a)
 except (Refused,MemoryError,RecursionError)as e:complete=False;reason=str(e)
 R=dict(scope='TRAIN general public byte-pattern classifier, linked actual cell options, full joint code; no heldout',trace=report,baseline_joint_bytes=len(base),old_joint_bytes=len(base_cp),old_hits=old['hits'],inventory=reports,stats=dict(stat),complete_offered=complete,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if best:R.update(winner_bytes=len(best[2]),hits=best[3],NLL=[-best[4][1]/scale,-best[4][0]/scale],paid_gain_vs_same_input=[(best[0]-baseline[1])/scale,(best[1]-baseline[0])/scale],paid_gain_vs_current=[(best[0]-inc)/scale,(best[1]-(old['raw'][0]-8*len(base_cp)*scale))/scale]);Path('phase177_pattern_joint.private.bin').write_bytes(best[2])
 else:R['winner']=False
 return R
if __name__=='__main__':
 R=run(sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5]));Path('phase177_pattern_type.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
