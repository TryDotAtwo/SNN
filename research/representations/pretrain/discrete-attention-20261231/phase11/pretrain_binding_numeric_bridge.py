"""Numerical ABI-conditioned name grounding: support scan only, never execute source. 
Preserve all actual bytes outside a lexical name span. Only exact canonical single nonnegative integer raw RHS or an immutable older integer alias is stored by literal policy; optional additional branch obtains a candidate value from the frozen learned numeric program on the RHS via the learned read wrapper. These are candidate operations, not claims of external language/execution semantics. No gold answer or future bytes enter the mapper.
"""
import re,collections,hashlib,time
from pretrain_name_binding import rows,witnesses,readkey,writeval
from compute_support import parse
ID=re.compile(rb'[A-Za-z_][A-Za-z_0-9]*')
NAT=re.compile(rb'(?:0|[1-9][0-9]*)\Z')
def ground(body,env):
 return ID.sub(lambda m:env.get(m.group(),m.group()),body)
def program(raw,bank,cap):
 from compute_fit import trigger
 k,a=parse(raw);r=bank.get(k)
 return trigger(r,k,a,cap) if r is not None else (None,0)
def scan(R,D,t,bank=None,cap=None,skeletons=(),eval_rhs=False):
 stats=collections.Counter();docs=set();unseen_hits=set()
 for seq in D:
  env={}
  for off,i in enumerate(seq):
   r=R[i];k=readkey(t,r.body);w=writeval(t,r.body)
   if k is not None:
    word=ground(k,env) if k not in env else env[k]
    if word!=k:
     stats['changed_raw_queries']+=1
     proposal=r.indent+t[2]+word+t[3]+r.ending
     k1,args=parse(proposal)
     if k1 in skeletons:stats['in_preregistered_fit_input_support']+=1
     if bank is not None:
      p,weight=program(proposal,bank,cap);q,w0=program(r.raw,bank,cap)
      if p is not None and off+1<len(seq):
       y=R[seq[off+1]].raw
       stats['new_program_active']+=1
       if q is None:stats['old_absent_new_active']+=1
       if p!=q:
        stats['different_output']+=1
        if p==y:stats['new_exact']+=1;docs.add(r.doc);unseen_hits.add(p)
        if q==y:stats['lost_copy']+=1
   if w is not None:
    key,body=w;v=env.get(body)
    if v is None and NAT.fullmatch(body):v=body
    if v is None and eval_rhs and bank is not None:
     body2=ground(body,env);op=r.indent+t[2]+body2+t[3]+r.ending;candidate,j=program(op,bank,cap)
     if candidate is not None:
      cv=candidate.strip()
      if NAT.fullmatch(cv):v=cv;stats['numeric_write_votes']+=1
    if v is None:env.pop(key,None)
    else:env[key]=v;stats['numeric_writes']+=1
 return dict(stats=stats,new_hit_docs=len(docs),new_output_values=len(unseen_hits))
def run(fit,bank=None,cap=None,layout_support=()):
 # Re-acquire raw binding grammar from the SAME authorized FIT subset; no locked inner records.
 R,D=rows(fit);E,V,_=witnesses(R,D);out=[]
 for t in E:
  if len(V[t])>=2:
   variants=[[False,scan(R,D,t,bank,cap,layout_support,False)]]
   if bank is not None:variants.append([True,scan(R,D,t,bank,cap,layout_support,True)])
   out.append(dict(shape=[p.hex() if p is not None else None for p in t],modes=variants))
 return dict(fit_docs=len(fit),rows=len(R),cases=out)
