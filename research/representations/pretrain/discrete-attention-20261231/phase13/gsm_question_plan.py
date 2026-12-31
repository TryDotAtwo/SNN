"""Question-conditioned numerical protocol, distinct from free raw LM.
Extract actual verified arithmetic events from frozen learned raw causal model.
The supplied source has explicit authored calculation traces; no external AST,
calculator marker, final-answer marker or TEST data is used to fit.
"""
import sys,json,math,time,hashlib,collections,re,gzip
from fractions import Fraction
from gsm_raw_arithmetic import LEX,OPS,apply,render
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
from gsm_compose_deploy import ComposedLM,unpack_comp
from collections import defaultdict,Counter
def lex_values(x):
 return tuple(Fraction(m.group().decode()) for m in LEX.finditer(x))
def tree(ids,ranks,right):
 # Canonical typed expression shape independent of leaf value.
 vals=[0];ops=[]
 def red():
  b=vals.pop();a=vals.pop();i=ops.pop();vals.append((i,a,b))
 for j,i in enumerate(ids,1):
  while ops and (ranks[ops[-1]]>ranks[i] or (ranks[ops[-1]]==ranks[i] and not right)):red()
  ops.append(i);vals.append(j)
 while ops:red()
 return vals[0]
class TraceLM(ComposedLM):
 def __init__(self,B,order,rules,conf):
  super().__init__(B,order,rules,conf)
  # Data-derived composition group with maximal genuinely arithmetic opcode
  # diversity; all its members already selected by raw NLL, no named marker.
  self.core=max(conf,key=lambda k:(len({i for i in self.group[k].values() if i<6}),len(self.group[k])))
 def reset(self):
  super().reset();self.trace=[];self.meta=None
 def predict_atom(self,op,bd,suf,oid,v,a,b):
  q=super().predict_atom(op,bd,suf,oid,v,a,b);self.meta=None
  if q is None or oid>=6 or (bd,suf)!=self.core:return q
  ranks,right=self.conf[self.core];mp=self.group[self.core]
  i=len(self.history)-2;ids=[oid]
  while i>0:
   raw=self.history[i][1]
   if raw not in mp:break
   ids.append(mp[raw]);i-=1
  if any(o not in ranks or o>=6 for o in ids):return q
  x=tuple(y for y,_ in self.history[i:])
  if len(x)!=len(ids)+1:return q
  ids=tuple(reversed(ids));shape=tree(ids,ranks,right)
  self.meta=(x,shape,Fraction(q.decode()),self.pos)
  return q
 def trace_observe(self,c):
  done=self.pending is not None and self.at+1==len(self.pending)
  good=self.good and done and c==self.pending[-1]
  meta=self.meta
  self.observe(c)
  if good and meta is not None:self.trace.append(meta)
def strval(x):return str(x)
def parseval(x):return Fraction(x)
def refjson(r):
 return [r[0],strval(r[1]) if r[0]=='c' else r[1]]
def extract(fname,base,grammar,compose,out):
 t=time.perf_counter();B,o=unpackbase(open(base,'rb').read());o2,R=unpackgrammar(open(grammar,'rb').read());assert o==o2
 M=TraceLM(B,o,R,unpack_comp(open(compose,'rb').read()));P=[];stats=Counter();groups=Counter();exact=Counter();litfree=0
 for line in open(fname,'rb'):
  z=json.loads(line);q=z['question'].encode();a=z['answer'].encode();d=q+b'\n'+a;qs=lex_values(q)
  nums=list(LEX.finditer(a));stats['docs']+=1
  if not nums:continue
  m=nums[-1];y=Fraction(m.group().decode())
  if m.start() and a[m.start()-1:m.start()]==b'-':y=-y
  # Target is last observed numeric span, explicitly auxiliary numeric task.
  M.reset()
  for c in d:M.trace_observe(c)
  tr=[(x,shape,v,pos) for x,shape,v,pos in M.trace if pos>=len(q)+1]
  stats['has_trace']+=bool(tr);stats['events']+=len(tr)
  vals=[];nodes=[]
  for x,shape,v,pos in tr:
   leaves=[]
   for f in x:
    refs=[('q',k) for k,z in enumerate(qs) if z==f]+[('r',k) for k,z in enumerate(vals) if z==f]
    # Const remains a legal alternative even if same value occurs in question.
    refs.append(('c',f));leaves.append(tuple(refs))
   nodes.append((shape,leaves));vals.append(v)
  finals=[i for i,v in enumerate(vals) if v==y]
  if finals:
   stats['final_matches_trace']+=1
   # One candidate per matching computed final; keep separate provenance.
   for fi in finals:
    selected=nodes[:fi+1]
    # candidate uses all preceding accepted events; dead nodes can later be
    # eliminated only with proven liveness, no assumed last producer.
    sig=(len(qs),tuple(repr(sh) for sh,_ in selected),fi)
    groups[sig]+=1;exact[(qnorm(q),sig)]+=1
    stats['final_candidates']+=1
    no_const=all(any(r[0]!='c' for r in refs) for _,leaves in selected for refs in leaves)
    stats['all_operands_have_refs']+=no_const
    unique=all(sum(r[0]!='c' for r in refs)==1 for _,leaves in selected for refs in leaves)
    stats['unique_nonliteral_refs']+=unique
    P.append({'q':q.decode(),'qv':list(map(strval,qs)),'y':strval(y),'doc':hashlib.sha256(q+b'\0'+a).hexdigest(),'nodes':[(sh,[[refjson(r) for r in rr] for rr in leaves]) for sh,leaves in selected],'final':fi})
  else:P.append({'q':q.decode(),'qv':list(map(strval,qs)),'y':strval(y),'doc':hashlib.sha256(q+b'\0'+a).hexdigest(),'nodes':None,'final':None})
 stats['shape_groups']=len(groups);stats['shape_repeated_groups']=sum(n>=2 for n in groups.values());stats['shape_repeated_candidates']=sum(n for n in groups.values() if n>=2)
 stats['exact_question_shape_repeated_groups']=sum(n>=2 for n in exact.values());stats['exact_question_shape_repeated_candidates']=sum(n for n in exact.values() if n>=2)
 result={'stats':dict(stats),'seconds':time.perf_counter()-t,'core_boundary_hex':[x.hex() for x in M.core]}
 print(result);open(out+'_support.json','w').write(json.dumps(result,indent=2))
 # Local derived trace observations; never publish question/source records.
 with gzip.open(out+'.json.gz','wt') as f:json.dump(P,f,separators=(',',':'))
def qnorm(q):
 return LEX.sub(b'\x00',q.lower())
if __name__=='__main__':extract(*sys.argv[1:])