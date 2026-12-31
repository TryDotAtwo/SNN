"""Jointly learn one genuinely shared causal raw addressing instruction and its
b-bit native value code. Existing sites/tickets selected only by actual sharing
in the frozen head, not by a hand-picked name, field, or favorable outcome.
Zero exact full-value hits do NOT imply a zero-gain coarse source.
"""
import math
from collections import Counter,defaultdict
from pretrain_record_objects_fit import unpack,cpbytes
from pretrain_record_objects_memory import Memory
from pretrain_record_objects_base import add
from pretrain_record_objects_valuebits import path,logs_bg,Hist,coef,fit
from pretrain_value_selector import LN2,vi
class Stats:
 def __init__(self):self.A=defaultdict(float);self.C=0.;self.U=0.;self.exact=0;self.reads=0
def table(H):
 b=defaultdict(list)
 for k,(p,j) in H.items():
  if p[0]==3:b[p].append((k,j))
 return [(p,sorted(s)) for p,s in b.items() if len(s)>1]
def collect(docs,bg,head,keep_paths=False,lexical_control=False):
 H=unpack(head);block=table(H)
 if len(block)!=1:raise ValueError('this pre-registered witness expects the one actually tied block; supply caller grouping for other domains')
 p0,targets=block[0];rankcap=max((p[1]+1 for p,j in H.values() if p[0]==0),default=0);F=dict(targets);S=defaultdict(Stats);terms=set();N=0;calls=0;vocab=set()
 for doc in docs:
  mem=Memory(bg);pos=defaultdict(Hist);typ=defaultdict(Hist);odds=0.;t=0
  for ctx,pre,y,c,lp,m in bg.events(doc):
   j=F.get(ctx);h=pos[ctx[1]];z=typ[ctx];yy=path(y,c)
   if j:
    N+=1;f=j/256;lf=math.log(f);miss=math.log1p(-f);cc,w0,w1=coef(h,z,odds);context=doc[max(0,t-bg.wb.order):t]
    W=logs_bg(bg,context,y,c);truth=[]
    for n,q in zip(yy,W):
     em=w0*h.c[n]+w1*z.c[n];u=add(math.log(cc)+q,math.log(em) if em else -math.inf);lg=max(u,lp);truth.append((n,add(0.,lf-miss-lg),-lg))
    if c:terms.add(yy[-1])
    memo={}
    from itertools import chain
    recent=(((0,a),mem.history[-1-a],None) for a in range(min(len(mem.history),rankcap))) if lexical_control else ()
    for prog,v,_ in chain(mem.candidates(pre),recent):
     if prog[0] not in ((0,1,3,5) if lexical_control else (3,)):continue
     calls+=1;st=S[prog];st.reads+=1;st.C+=miss;st.exact+=v==y if c else v.startswith(y)
     a=memo.get(v)
     if a is None:
      nn=path(v);a=[]
      for k,n in enumerate(nn):
       if k<len(yy):
        if n!=yy[k]:break
        a.append(truth[k])
       elif c:break
       else:a.append((n,add(0.,lf-miss-lp),-lp))
      memo[v]=a
     for n,reward,_ in a:st.A[n]+=reward
     st.U+=a[-1][2] if a else 0.
     if prog==p0:vocab.add(v)
   if c:
    l=0.
    for i in range(t,t+len(y)):p,_=bg.pr(doc,i);l+=math.log(p)
    l+=math.log(bg.pr(doc,t+len(y))[1])
    def one(k,l):
     if not k.n:return l
     u=len(k.leaves);a=k.c[yy[-1]];return add(math.log(a) if a else -math.inf,math.log(u)+l)-math.log(k.n+u)
    odds+=one(z,one(h,l))-l;h.write(y,yy);z.write(y,yy);mem.field(y)
    if m==10:mem.record(pre+(y,))
    t+=len(y)+1
   else:t+=len(y)
 return p0,targets,S,terms,N,calls,len(vocab)
def blockwire(targets,p,tree):
 return b'JP1'+vi(len(targets))+b''.join(vi(k[0])+vi(k[1])+bytes([j]) for k,j in targets)+cpbytes(p)+tree
def solve(p0,targets,S,terms,L):
 # Absolute score is all offers asleep plus available-event miss baseline + hit-prefix rewards.
 best={};novel={};old={};cost=0
 def update(D,b,obj):
  if b not in D or (obj['net_gain_nats'],-obj['wire_bytes'],tuple(-n for n in obj['program']))>(D[b]['net_gain_nats'],-D[b]['wire_bytes'],tuple(-n for n in D[b]['program'])):D[b]=obj
 for p in sorted(S,key=lambda p:(p!=p0,-S[p].U,p)):
  st=S[p]
  # Conservative value-only pruning against all destinations (including zero-hit exemplars).
  if p!=p0 and best and st.U<min(x['net_gain_nats'] for x in best.values()) and (st.exact or (novel and st.U<min(x['net_gain_nats'] for x in novel.values()))):continue
  cost+=1;xx=fit(st.A,terms,L)
  for x in xx:
   b=x['allowed_payload_bits'];tree=bytes.fromhex(x['wire_hex']);w=blockwire(targets,p,tree);g=x['raw_gain_nats']+st.C
   o=dict(program=list(p),assigned_reads=st.reads,exact_identity_hits=st.exact,raw_gain_nats=g,net_gain_nats=g-len(w)*8*LN2,wire_bytes=len(w),wire_hex=w.hex(),tree_leaves=x['leaves'],leaf_budget=1<<b,optimistic_bound_nats=st.U)
   update(best,b,o)
   if st.exact==0:update(novel,b,o)
   if p==p0:update(old,b,o)
 return dict(fixed_operation=old,joint=best,joint_zero_exact_hits=novel,program_dp_calls=cost)
