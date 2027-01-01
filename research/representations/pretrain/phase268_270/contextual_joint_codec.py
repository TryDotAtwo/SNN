"""Canonical sharing of contextual model definitions with already decoded
accepted base. Arbitrary schema/recipe/ops have literal fallback; aliases
are exact definitions, never source fingerprints. Choose shorter full CP.
"""
from fractions import Fraction as F
from causal_native_package import Reader,finish,u,blob,index
from phase234_query_library import decode
from joint_query_fixed_head import query_prefix
from context_key_graph import Schema,Route,Port
from context_key_program import Program,Step
from contextual_join_recipe import Keys,ContextRecipe,Feature
from contextual_joint_model import Model
from raw_typed_answer import compact_answer_wire,compact_answer_read
from phase194_joint_local import read_local
from causal_join_emitter import Recipe
from joint_latent_parse import Refused
from latent_relation_head import NEUTRAL
from latent_relation_head_fit import primitive

def shortest(A):return min(A,key=lambda w:(len(w),w))

def shared_schema(S):
 # Reuse exact ordered port lists across routes (arbitrary graph schemas).
 I=tuple(sorted({r.ports for r in S.routes},key=lambda R:b''.join(p.wire()for p in R)));J={R:i for i,R in enumerate(I)}
 p=u(S.target_field)+u(len(I))+b''.join(u(len(R))+b''.join(p.wire()for p in R)for R in I)+u(len(S.routes))+b''.join(u(r.field)+u(r.template)+u(J[r.ports])for r in S.routes)
 return shortest((b'\0'+blob(S.wire()),b'\1'+p))
def read_schema(R,G,bank):
 t=R.raw(1)[0]
 if t==0:return Schema.read(R.blob(),G,bank)
 if t!=1:raise ValueError('actual contextual schema code')
 j=R.uint();I=tuple(tuple(Port.read(R)for _ in range(R.uint()))for _ in range(R.uint()))
 return Schema(G,bank,j,tuple(Route(R.uint(),R.uint(),I[index(R.uint(),len(I))])for _ in range(R.uint())))

def recipe_body(R,S,D):
 B=R.base.wire(S.G);A=[b'\1'+blob(B)]
 for i,r in enumerate(D):
  if r.wire(S.G)==B:A.append(b'\0'+u(i))
 q=bytes((R.mode,))+shortest(A)
 # Every contextual feature is already an actual port of its route.
 for a,f in zip(R.base.atoms,R.features):
  n=S.namespace(a.route,f.ref)if f.namespace is None else f.namespace;R0=S.D[a.route].ports;i=R0.index(Port(f.ref,n))
  q+=u(f.group)+u(2*i+(f.namespace is not None))
 return q

def read_recipe(R,S,D):
 mode=R.raw(1)[0];tag=R.raw(1)[0]
 if tag==0:B=D[index(R.uint(),len(D))]
 elif tag==1:
  z=R.blob();Q=Reader(z);B=Recipe.read(Q,S.G);finish(Q,B.wire(S.G))
 else:raise ValueError('actual prior base recipe reference')
 F0=[]
 for a in B.atoms:
  g,i=R.uint(),R.uint();P=S.D[a.route].ports;p=P[index(i//2,len(P))];F0.append(Feature(g,p.ref,p.namespace if i%2 else None))
 return ContextRecipe(B,tuple(F0),mode)

def normalize_groups(K,R):
 # A universal default is exactly equivalent when all physically used
 # groups have the same complete output slice; no global raw inspection.
 full=tuple(range(len(K.program.outputs)))
 if K.groups and all(K.outputs(f.group)==full for f in R.features):return Keys(K.program)
 return K

def body(M):
 K=normalize_groups(M.K,M.R);P=K.program;S=P.schema;R=M.R
 z=shared_schema(S)+u(P.modulus)+u(len(P.steps))+b''.join(s.wire(S)for s in P.steps)+u(len(P.outputs))+b''.join(map(u,P.outputs))
 z+=u(len(K.groups))+b''.join(u(g)+u(len(I))+b''.join(map(u,I))for g,I in K.groups)
 z+=recipe_body(R,S,M.D)+u(M.a.numerator)+u(M.a.denominator)+u(len(M.rows))+b''.join(blob(c)+compact_answer_wire(r,len(M.answers))for c,r in M.rows)
 return z
def wire(M):
 K=normalize_groups(M.K,M.R)
 if K!=M.K:M=Model(M.base,K,M.R,M.a,M.rows)
 x=b'JQC2'+M.base[4:]+body(M)
 return shortest((M.wire(),x))
def read(w):
 if w[:4]==b'JQC1':M=Model.read(w)
 else:
  R=Reader(w)
  if R.raw(4)!=b'JQC2':raise ValueError('actual full contextual shared codec')
  base=query_prefix(R);old,bank,G,D,t=decode(base);S=read_schema(R,G,bank);q=R.uint();T=tuple(Step.read(R,S)for _ in range(R.uint()));O=tuple(R.uint()for _ in range(R.uint()));P=Program(S,q,T,O)
  K=Keys(P,tuple((R.uint(),tuple(R.uint()for _ in range(R.uint())))for _ in range(R.uint())));J=read_recipe(R,S,D);a=F(R.uint(),R.uint());_,A=read_local(old);B=A[-1]if isinstance(A,tuple)else A
  H=tuple((R.blob(),compact_answer_read(R,len(B.answers)))for _ in range(R.uint()));M=Model(base,K,J,a,H)
  finish(R,b'JQC2'+base[4:]+body(M))
 if wire(M)!=bytes(w):raise ValueError('actual canonical shortest contextual checkpoint')
 return M
def build(base,K,R,P):
 if not P.rate:return base
 if not 0<P.rate<1:raise Refused('actual positive original joint reserve')
 H=[]
 for c,w in P.rows:
  q=tuple(x/P.rate for x in w)
  if q[0]<=0:raise Refused('actual positive old-answer reserve')
  v=primitive(q)
  if v!=NEUTRAL:H.append((c,v))
 return wire(Model(base,K,R,P.rate,H))
