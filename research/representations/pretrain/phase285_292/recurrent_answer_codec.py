"""JRA2 exact shared default route semantics and grammar-grid schema.
Canonical shortest physical checkpoint with JRA1 literal fallback.
No source/answer fingerprint, only already decoded program definitions.
"""
from causal_native_package import u,blob,Reader as Code,finish,index
from recurrent_answer_model import Model,Readout,bank_wire,bank_read,sig_wire,sig_read,program_wire,program_read
from recurrent_raw_context import MemoryKeys,append_templates
from persistent_graph_program import Program,Template,_pat_wire,_pat_read
from persistent_incidence_memory import Spec
from persistent_incidence_rewrite import Rewrite
from contextual_joint_codec import shared_schema,read_schema
from context_key_graph import Schema,Route,Port
from phase234_query_library import decode as decode_query
from phase194_joint_local import read_local
from joint_query_fixed_head import query_prefix
from raw_typed_answer import compact_answer_wire,compact_answer_read

def shortest(A):return min(A,key=lambda z:(len(z),z))

def schema_wire(S):
 A=[b'\0'+shared_schema(S)]
 D={(r.field,r.template):r.ports for r in S.routes};m=len(S.G.templates)
 if len(D)==S.target_field*m and all((j,k)in D for j in range(S.target_field)for k in range(m)):
  R=tuple(D[j,0]for j in range(S.target_field))
  if all(D[j,k]==R[j]for j in range(S.target_field)for k in range(m)):
   A.append(b'\1'+u(S.target_field)+b''.join(u(len(V))+b''.join(p.wire()for p in V)for V in R))
 return shortest(A)

def schema_read(R,G,bank):
 t=R.raw(1)[0]
 if t==0:return read_schema(R,G,bank)
 if t!=1:raise ValueError('actual shared schema layout')
 n=R.uint();V=tuple(tuple(Port.read(R)for _ in range(R.uint()))for _ in range(n))
 return Schema(G,bank,n,tuple(Route(j,k,V[j])for j in range(n)for k in range(len(G.templates))))

def program_body(K):
 S=K.schema;P=K.program;A=append_templates(S);V=tuple((i,P.templates[j])for i,j in enumerate(K.routes)if P.templates[j]!=A[i])
 z=u(0 if P.modulus is None else P.modulus)+u(len(P.patterns))+b''.join(_pat_wire(p,P.spec)for p in P.patterns)+u(len(P.rewrites))+b''.join(r.payload(P.spec)for r in P.rewrites)
 a=b'\0'+u(len(V))+b''.join(u(i)+t.wire(P)for i,t in V)
 R=tuple(sorted({t for i,t in V},key=lambda t:t.wire(P)));I={t:i for i,t in enumerate(R)}
 b=b'\1'+u(len(R))+b''.join(t.wire(P)for t in R)+u(len(V))+b''.join(u(i)+u(I[t])for i,t in V)
 return z+shortest((a,b))

def program_body_read(R,S,P0=None):
 P0=Spec.from_schema(S)if P0 is None else P0;q=R.uint()or None;P=tuple(_pat_read(R,P0)for _ in range(R.uint()));A=tuple(Rewrite.read_payload(R,P0)for _ in range(R.uint()));X=Program(P0,P,A,(),q);T=list(append_templates(S));k=R.raw(1)[0]
 if k==0:V=tuple((R.uint(),Template.read(R,X))for _ in range(R.uint()))
 elif k==1:
  D=tuple(Template.read(R,X)for _ in range(R.uint()));V=tuple((R.uint(),D[index(R.uint(),len(D))])for _ in range(R.uint()))
 else:raise ValueError('actual default-template deviation layout')
 if len({i for i,t in V})!=len(V):raise ValueError('actual unique edited route definition')
 for i,t in V:T[index(i,len(T))]=t
 Q=Program(P0,P,A,tuple(T),q)
 return MemoryKeys(S,Q,tuple(range(len(T))),())

def tail(M):
 R=M.reads;n=len(M.answers);a=bytes((int(M.prior_only),))+u(len(R))+b''.join(r.wire()for r in R)+compact_answer_wire(M.default,n);T=M.rows;q=u(len(T))+b''.join(sig_wire(s,R)for s,r in T)
 x=b'\0'+q+b''.join(compact_answer_wire(r,n)for s,r in T);B=tuple(sorted({r for s,r in T},key=lambda r:compact_answer_wire(r,n)));I={r:i for i,r in enumerate(B)};y=b'\1'+q+u(len(B))+b''.join(compact_answer_wire(r,n)for r in B)+b''.join(u(I[r])for s,r in T)
 return a+shortest((x,y))

def body(M):
 return bank_wire(M.oldbank,M.K.schema.bank)+schema_wire(M.K.schema)+program_body(M.K)+tail(M)

def virtual_body(M):
 S=M.K.schema;P=M.K.program.spec;raw=Spec.from_schema(S).ports
 if P.ports[:len(raw)]!=raw or len(P.ports)<=len(raw):raise ValueError('actual nonempty extra typed virtual routes')
 V=P.ports[len(raw):]
 return bank_wire(M.oldbank,S.bank)+schema_wire(S)+u(len(V))+b''.join(u(len(r))+b''.join(map(u,r))for r in V)+program_body(M.K)+tail(M)

def wire(M):
 if M.K.program.spec!=Spec.from_schema(M.K.schema):return b'JRA3'+M.base[4:]+virtual_body(M)
 x=b'JRA2'+M.base[4:]+body(M)
 return shortest((M.wire(),x))

def read(w):
 if w[:4]==b'JRA1':M=Model.read(w)
 else:
  R=Code(w)
  tag=R.raw(4)
  if tag not in (b'JRA2',b'JRA3'):raise ValueError('actual shared recurrent answer checkpoint')
  base=query_prefix(R);old,bank,G,D,t=decode_query(base);B=bank_read(R,G,bank);S=schema_read(R,G,B);P0=Spec.from_schema(S)
  if tag==b'JRA3':
   V=tuple(tuple(R.uint()for _ in range(R.uint()))for _ in range(R.uint()))
   if not V:raise ValueError('actual virtual route descriptor')
   P0=Spec(P0.ports+V)
  K=program_body_read(R,S,P0);p=R.raw(1)[0]
  if p not in(0,1):raise ValueError('actual prior/query dispatch')
  A=tuple(Readout.read(R)for _ in range(R.uint()));_,Z=read_local(old);n=len(Z[-1].answers if isinstance(Z,tuple)else Z.answers);d=compact_answer_read(R,n);k=R.raw(1)[0];C=tuple(sig_read(R,A)for _ in range(R.uint()))
  if k==0:T=tuple(compact_answer_read(R,n)for _ in C)
  elif k==1:
   B=tuple(compact_answer_read(R,n)for _ in range(R.uint()));T=tuple(B[index(R.uint(),len(B))]for _ in C)
  else:raise ValueError('actual recurrent answer row layout')
  M=Model(base,K,A,d,tuple(zip(C,T)),bool(p));finish(R,tag+base[4:]+(virtual_body(M)if tag==b'JRA3'else body(M)))
 if wire(M)!=bytes(w):raise ValueError('actual shortest canonical recurrent checkpoint')
 return M
