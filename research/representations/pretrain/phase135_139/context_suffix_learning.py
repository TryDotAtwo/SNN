"""Source-induced suffix context tree proposal, actual RLL1 code.
Neutral posterior row counts are an EM/Jensen surrogate only. Tree
DP uses two physically motivated local tariff projections; sharing
can reverse local ordering, so deferred policies are NOT excluded.
Actual whole canonical RLL model and complete positive forest score
are authoritative. No target-dependent dispatch.
"""
from fractions import Fraction as F
from dataclasses import replace
from collections import Counter
from bisect import bisect_left
from role_context_evidence import Box
from role_context_partition import row_score,optimum
from latent_role_program import Op,Limits,role_sign
from role_operator_library import Function,FunctionBank,Program,New,Ref,Binding,SuffixPolicy,LibraryModel,binding_wire,policy_wire
from causal_native_package import u,blob
from predictive_state_operations import Refused,ticks
from role_chain_score import box_ticks

def floor(x):return x.numerator//x.denominator
def ceil(x):return -floor(-x)
def cells(m,p,S):
 l,h=box_ticks(*m,S);a,b=box_ticks(*p,S)
 P=((S+a,S+b),(S-b,S-a));Y=((S+l,S+h),(S-h,S-l))
 return tuple(Box(x0*Y[0][0],x1*Y[0][1],x0*Y[1][0],x1*Y[1][1])for x0,x1 in P)
def row_opt(B):
 for s,x,y in ((1,B.pl,B.mh),(-1,B.ml,B.ph)):
  if x>y:return F(s*(x-y),x+y)
 return F(0)
def fit_op(n,B,scale,bits):
 """Common finite ticket denominator: bound whole-path quantization
 regret by one byte as in shared-row ticket rounding. Alternative
 one-byte signed coefficient width is actual physical route."""
 D=3+3*n//8;Q={D,min(D,1+((1<<7)-1)//2)};best=None;opts=tuple(row_opt(x)for x in B)
 for d in Q:
  vals=[]
  for z,c in zip(opts,B):
   a=z*d;A={max(1-d,min(d-1,k))for k in (floor(a),ceil(a))};X=[]
   for k in A:
    t=F(k,d);q=(1+t)/2;L=ticks(q,bits)[0];R=ticks(1-q,bits)[0];X.append((c.ph*L+c.mh*R,t))
   vals.append(max(X,key=lambda x:(x[0],-abs(x[1])))[1])
  a,b=vals
  if not a and not b:continue
  A=Op.table(1,(a,b));Z=Op.sparse(1,(((),(a+b)/2),((0,),(a-b)/2)));op=min((A,Z),key=lambda x:(len(x.wire()),x.wire()))
  lo,hi=row_score(n,tuple(enumerate(B)),scale,bits,lambda j:(1+vals[j])/2)
  v=lo-8*len(blob(Function(1,0,op).wire()))*(1<<bits)
  if best is None or v>best[0]:best=(v,op,lo,hi)
 return None if best is None else best[1:]

def context_counts(nodes,calls,leaves,G,means,W,bits):
 S=1<<bits;B=[(Box(),Box())for _ in nodes]
 for i,j in zip(calls,leaves):
  p=int(G.parent[i])
  if p<0:raise ValueError('actual causal active call')
  a,b=cells(means.get(i),means.get(p),S);x,y=B[j];B[j]=(x+a,y+b);W.charge(1,len(B)*2,'actual suffix leaf joint neutral counts')
 for j in range(len(nodes)-1,0,-1):
  p=nodes[j][0];x,y=B[p];a,b=B[j];B[p]=(x+a,y+b)
 return B,4*S*S

def local_fee(op,w,max_id,selector,route):
 # Actual direct per-rule record, plus standalone function/program/
 # binding overhead. Optimistic shared route omits duplication;
 # NEITHER local comparison is a global code dominance.
 rule=0 if not w else min(len(blob(w[::-1]))+len(u(0)),len(u(0))+len(blob(b''))+len(u(0)))
 if route=='direct': 
  rule=0 if not w else len(blob(w[::-1]))+len(u(max_id))
  rule+=len(blob(Function(1,0,op).wire()))+len(blob(Program(1,(New(max_id,(Ref(0,0),)),)).wire()))+len(blob(binding_wire(Binding(max_id,selector))))
 return rule

def propose(nodes,calls,leaves,G,M,means,W,bits):
 B,scale=context_counts(nodes,calls,leaves,G,means,W,bits);S=1<<bits;children=[[]for _ in nodes];witness={};F0={};meta=Counter()
 for j,n in enumerate(nodes):
  p,entry,common,rep,count,inc,terminal=n
  if p>=0:children[p].append(j)
  # Terminal BOS predicate needs general Context, not plain suffix.
  if terminal:meta['terminal_context_deferred']+=1;continue
  if j and count<=8*min(len(blob(b'\0'))+len(u(0)),len(u(0))+len(blob(b''))+len(u(0))):meta['small_source_context_deferred']+=1;continue # priority only, actual minimum nonempty rule tariff
  t=int(G.pos[calls[rep]]);d=G.doc(calls[rep]);w=G.raw[t-entry:t]
  if t-entry<G.O[d]or len(w)!=entry or (j==0)!=(entry==0):raise ValueError('actual causal suffix literal witness')
  a=fit_op(count,B[j],scale,bits)
  if a is not None:F0[j]=a;witness[j]=w
  meta['fit_context_nodes']+=1;W.charge(1,2*len(nodes)+len(F0),'actual context node code proposal')
 sel=M.roles[0].call.selectors;max_id=len(nodes)-1;out=[]
 for route in ('direct','optimistic_shared'):
  R=[(0,(),0,0)for _ in nodes]
  for j in range(len(nodes)-1,-1,-1):
   v=sum(R[k][0]for k in children[j]);A=tuple(i for k in children[j]for i in R[k][1]);l=sum(R[k][2]for k in children[j]);h=sum(R[k][3]for k in children[j])
   z=(v,A,l,h)
   if j in F0:
    op,a,b=F0[j];v=a-8*S*local_fee(op,witness[j],max_id,sel,route)
    if v>z[0]:z=(v,(j,),a,b)
   R[j]=z;W.charge(1,len(nodes)+len(z[1]),'actual source suffix partition priority')
  out.append((route,R[0][1],R[0][2],R[0][3]))
 return out,F0,witness,dict(meta)

def materialize(M,A,F0,witness):
 if not A:return None
 keys=tuple(sorted(set(F0[i][0].wire()for i in A)));I={w:i for i,w in enumerate(keys)};ops=tuple(Op.read(w)for w in keys)
 bank=FunctionBank((),tuple(Function(1,0,x)for x in ops));programs=tuple(Program(1,(New(i,(Ref(0,0),)),))for i in range(len(ops)))
 b=None;rules=[];sel=M.roles[0].call.selectors
 for j in A:
  x=Binding(I[F0[j][0].wire()],sel);w=witness[j]
  if not w:b=x
  else:rules.append((w,x))
 P=SuffixPolicy(b,tuple(rules));C=LibraryModel(M.old,bank,programs,(replace(M.roles[0],call=None),),(P,))
 z=C.wire();D=LibraryModel.read(z)
 if D.wire()!=z or len(z)-len(M.old)!=C.payload_bytes:raise AssertionError('actual portable RLL code')
 return D,z

def mul(A,B):
 z=tuple(a*b for a in A for b in B);return min(z),max(z)
def dispatch(G,M,C,A,P,W):
 if C.old!=M.old or C.roles!=(replace(M.roles[0],call=None),)or len(C.policies)!=1 or not isinstance(C.policies[0],SuffixPolicy):raise ValueError('actual same role-clock RLL')
 sel=M.roles[0].call.selectors;policy=C.policies[0];L=Limits(max(1,len(G.raw)),G.N,G.N,2*G.N,max(1,len(G.raw)*8),W);out={}
 for i,p in zip(A,P):
  if p<0:continue
  t=int(G.pos[i]);d=G.doc(i);w=G.raw[max(G.O[d],t-policy.suffix_extent):t];x=policy.choose(None,None,w,None,None,L)
  if x is None:out[i]=(F(0),F(0));continue
  T=C.programs[x.program]
  if x.selectors!=sel or T.nargs!=1 or len(T.body)!=1 or T.body[0].args!=(Ref(0,0),):raise ValueError('actual same latest parent binding')
  op=T.body[0].op;out[i]=(C.bank.eval(op,(1,)),C.bank.eval(op,(-1,)))
 return out

def forest_score(A,P,means,rows,W,bits):
 # Actual full directed retained proper factor law, omitted neutral
 # components integrate one for ANY same parent conditional bank.
 lo=hi=0
 for side in (-1,1):
  D={};z=0
  for j in range(len(A)-1,-1,-1):
   i=A[j];p=P[j];l,h=means.get(i);x,y=(1+l,1-h)if side<0 else(1+h,1-l)
   a,b=D.pop(j,(F(1),F(1)));a*=x;b*=y
   if p<0:
    q=(a+b)/2
    if not q:raise Refused('actual positive source lower unresolved')
    z+=ticks(q,bits)[0 if side<0 else 1]
   else:
    f,g=rows[i];r=((1+f)*a+(1-f)*b)/2;s=((1+g)*a+(1-g)*b)/2
    a,b=D.get(p,(F(1),F(1)));D[p]=(a*r,b*s)
   W.charge(1,2*len(D),'actual dynamic row-bank positive forest')
  if D:raise AssertionError('actual complete directed forest')
  if side<0:lo=z
  else:hi=z
 # Matched detached predictor with identical decoded context + arg,
 # neutral posterior mean; source-only exact algebraic score.
 U=V=0
 for j,(i,p) in enumerate(zip(A,P)):
  if p<0:continue
  f,g=rows[i];a,b=means.get(A[p]);c,d=means.get(i)
  y=((f+g+(f-g)*a)/2,(f+g+(f-g)*b)/2);l,h=mul((c,d),(min(y),max(y)))
  if not 0<1+l<=1+h:raise ValueError('actual proper detached')
  U+=ticks(1+l,bits)[0];V+=ticks(1+h,bits)[1]
  W.charge(1,kind='actual matched neutral detached row-bank')
 return (lo,hi),(U,V)
