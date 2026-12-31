"""Exact proper symbolic word-source and stochastic channel composition
controls. Constructed independent/aliased operands, no corpus."""
from regular_operand import Word,FULL
from semantic_channel import *
from latent_program import *
from time import perf_counter
import json
t0=perf_counter();me=Meter()
W=Word((1,),(F(1,2),),((0,0,0,F(1,4)),(0,1,0,F(1,4))),me)
assert Word.read(W.pack()).pack()==W.pack()
z,N=W.prefix_length((bit(0),bit(1)),7,True)
a=F(1,2*256*256);b=F(1,8*256);c=F(1,16)
assert z==a+b+c
assert N["stop",0]==a+b and N["byte",0,0,0]==b+c and N["byte",0,1,0]==c
z,N=W.long((bit(0),),(bit(1),),credit=True)
assert z==F(1,32) and N["stop",0]==z and sum(v for k,v in N.items()if k[0]=="byte")==4*z
l,u=W.long_interval((bit(0),),(bit(1),),4);assert l<=z<=u
# Two-state cyclic SCC, exact left/right closure vs independent 2x2
# inverse; no assumption geometric scalar state.
M=Word((1,0),(F(1,2),F(1,3)),((0,0,1,F(1,2)),(1,1,0,F(1,3)),(1,0,1,F(1,3))))
T=((F(0),F(1,2)),(F(1,3),F(1,3)));D=(1-T[0][0])*(1-T[1][1])-T[0][1]*T[1][0]
I=(( (1-T[1][1])/D,T[0][1]/D),(T[1][0]/D,(1-T[0][0])/D))
head=M.forward(M.a,bit(0));tail=M.backward(M.s,bit(1))
truth=sum(head[i]*(I[i][j]-F(i==j))*tail[j]for i in range(2)for j in range(2))
assert M.long((bit(0),),(bit(1),))[0]==truth
# Producer reads actual first byte (or EOF fallback9), then stochastic
# copy or literal2. Consumer reads two supplied sampled intermediate
# one-byte values and emits both, not a predefined semantic op bank.
P=Program(3,1,1,3,(0,),9,(0,),{
 (0,DEFAULT):((Ins(READ_F,0,1),2),),
 (1,DEFAULT):((Ins(LAST,0,2),1),(Ins(EMIT,2,2),1)),
 (2,DEFAULT):((Ins(HALT),2),)})
Q=Program(5,2,0,5,(0,0),9,(0,),{
 (0,DEFAULT):((Ins(READ_F,0,1),1),),
 (1,DEFAULT):((Ins(LAST,0,2),1),),
 (2,DEFAULT):((Ins(READ_F,1,3),1),),
 (3,DEFAULT):((Ins(LAST,0,4),1),),
 (4,DEFAULT):((Ins(HALT),1),)})
S=SourceBank(((W,1,False,"source"),),cache_limit=100);run=Runtime(S,cache_limit=100)
A=Flow(S,True,run)
U=A.call(P,0,(0,),1,"producer")
alias=U.alias(1,2).call(Q,0,(1,2),3,"consumer")
ind=U.call(P,0,(0,),2,"producer").call(Q,0,(1,2),3,"consumer")
assert alias.mass(3,b"","prefix")==ind.mass(3,b"","prefix")==1
assert alias.mass(3,bytes((0,2)),"stop")==0
assert alias.equal(1,2)==1 and ind.equal(1,2)==F(1,2)
assert ind.mass(3,bytes((0,1)),"stop")==0 # shared original operand draw
z,N=ind.event(((3,"stop",bytes((0,2))),),True);assert z==F(1,16)
assert N[("program","producer"),(1,DEFAULT),Ins(LAST,0,2)]==1
assert N[("program","producer"),(1,DEFAULT),Ins(EMIT,2,2)]==1
assert N["source","source",("byte",0,0,0)]==1
assert alias.mass(3,bytes((0,0)),"stop")==F(1,8)and ind.mass(3,bytes((0,0)),"stop")==F(1,16)
# Joint output masks intersect, even if the same produced value queried
# via alias. Actual derivation mixture chooses one branch once.
assert ind.event(((1,"stop",bytes((0,))),(2,"stop",bytes((2,))),(3,"stop",(bit(0)|bit(1),bit(2)))))==F(1,16)
blend=Flow.mix((alias,ind),(F(1,3),F(2,3)),"parse")
z,N=blend.event(((3,"stop",bytes((0,2))),),True);assert z==F(1,24)and N["derivation","parse",1]==1
assert blend.mass(3,b"","prefix")==1
# Dropping no-longer-used handle is exact; marked producer choices not
# reconstructed, counts retained in semiring.
assert blend.drop(0,1,2).mass(3,bytes((0,2)),"stop")==z
# True original word first/last query. End-seek needs overlap profiles
# and long middle closure; complete source expected length conditional
# first0/last1 =3 for geometric STOP1/2.
L=Program(6,1,0,6,(0,),9,(0,),{
 (0,DEFAULT):((Ins(READ_F,0,1),1),),
 (1,DEFAULT):((Ins(LAST,0,2),1),),
 (2,DEFAULT):((Ins(SEEK_B,0,3),1),),
 (3,DEFAULT):((Ins(READ_B,0,4),1),),
 (4,DEFAULT):((Ins(LAST,0,5),1),),
 (5,DEFAULT):((Ins(HALT),1),)})
T=SourceBank(((W,2,True,"source"),),cache_limit=100)
F0=Flow(T,True,Runtime(T,cache_limit=100)).call(L,0,(0,),1,"edge")
z,N=F0.event(((1,"stop",bytes((0,1))),),True)
assert z==F(1,16)and N["source","source",("stop",0)]==1
assert sum(v for k,v in N.items()if k[:2]==("source","source")and k[2][0]=="byte")==3
assert F0.mass(1,b"","prefix")==1
# Finite joint latent source type: given type both draws independent
# deterministic word0 or1, marginal operands correlated, no product of
# marginals. Shared choice posterior exact.
def literal(c):return Word((1,0),(0,1),((0,c,1,1),))
B0=SourceBank(((literal(0),1,False,"type0a"),(literal(0),1,False,"type0b")))
B1=SourceBank(((literal(1),1,False,"type1a"),(literal(1),1,False,"type1b")))
J=MixtureBank(((F(1,2),B0),(F(1,2),B1)),"latent")
JF=Flow(J,True).call(Q,0,(0,1),2,"consumer")
assert JF.mass(2,bytes((0,1)),"stop")==0
z,N=JF.event(((2,"stop",bytes((1,1))),),True);assert z==F(1,2)and N["mixture","latent",1]==1
# Length-dependent fuel on generated finite intermediate true length
# allowed; direct truncated original source length request refuses.
V=Program(1,1,0,1,(1,),0,(0,),{(0,DEFAULT):((Ins(EMIT,7,0),1),)})
VV=U.call(V,0,(1,),4,"length")
assert VV.mass(4,bytes((7,7)),"stop")==1
try:A.call(V,0,(0,),4,"length");bad=False
except Refused:bad=True
assert bad
# A later SEEK-only client of an already-demanded prefix layout needs
# no source length or cursor content: exact empty virtual operand.
G=Program(2,1,0,2,(0,),0,(0,),{(0,DEFAULT):((Ins(SEEK_B,0,1),1),),(1,DEFAULT):((Ins(EMIT,3,1),1),)})
assert U.call(G,0,(0,),5,"seek").mass(5,bytes((3,)),"stop")==1
# Deferred profile births: only actual potentially-read originals need
# profile expansion; all untouched independent source factors integrate1.
J0=SourceBank(tuple((W,2,True,("unused",i))for i in range(10)))
JL=Runtime(J0,Meter({"source_profiles":8}),cache_limit=100)
JD=Flow(J0,True,JL).alias(0,100).call(L,0,(100,),101,"need")
z,N=JD.event(((101,"stop",bytes((0,1))),),True)
assert z==F(1,16)
assert all(k[1]==("unused",0)for k in N if k[0]=="source")
assert all(p[1:]==(-1,)*9 for p,V,D in JD.terms)
assert JL.meter.count["source_profiles"]==1 and JL.meter.count["source_profile_births"]==6
try:Flow(J0,runtime=Runtime(J0,Meter({"source_profiles":8})),lazy=False);bad=False
except Refused:bad=True
assert bad
# Independent check with all actually read original profiles eager.
JE=Flow(T,True,lazy=False).call(L,0,(0,),1,"edge")
assert JE.event(((1,"stop",bytes((0,1))),),True)==F0.event(((1,"stop",bytes((0,1))),),True)
# Exact marginal remains #P-hard even fixed tiny deterministic proper
# typed program modules, no uncertain source parser, no unbounded fuel.
def neg():
 return Program(3,1,0,3,(0,),0,(0,),{
 (0,DEFAULT):((Ins(READ_F,0,1),1),),
 (1,DEFAULT):((Ins(EMIT,0,2),1),),
 (1,0):((Ins(EMIT,1,2),1),),
 (2,DEFAULT):((Ins(HALT),1),)})
def bop(c): # short-circuit on c, AND if 0, OR if 1
 return Program(4,2,0,4,(0,0),c,(0,),{
 (0,DEFAULT):((Ins(READ_F,0,1),1),),
 (1,DEFAULT):((Ins(READ_F,1,2),1),),
 (1,c):((Ins(EMIT,c,3),1),),
 (2,DEFAULT):((Ins(LAST,0,3),1),),
 (3,DEFAULT):((Ins(HALT),1),)})
Pnot=neg();Pand=bop(0);Por=bop(1)
for a,b in product(range(2),repeat=2):
 assert Pnot.law((bytes((a,)),)).mass(bytes((1-a,)),"stop")==1
 assert Pand.law((bytes((a,)),bytes((b,)))).mass(bytes((a&b,)),"stop")==1
 assert Por.law((bytes((a,)),bytes((b,)))).mass(bytes((a|b,)),"stop")==1
R0=Word((1,0),(0,1),((0,0,1,F(1,2)),(0,1,1,F(1,2))))
Pident=Program(3,1,0,3,(0,),9,(0,),{(0,DEFAULT):((Ins(READ_F,0,1),1),),(1,DEFAULT):((Ins(LAST,0,2),1),),(2,DEFAULT):((Ins(HALT),1),)})
EQ=SourceBank(((R0,1,False,"p"),(R0,1,False,"q")))
E=Flow(EQ,True).call(Pident,0,(0,),2,"id").call(Pident,0,(1,),3,"id")
z,N=E.equal(2,3,True);assert z==F(1,2)and N["source","p",("byte",0,0,1)]==F(1,2)and N["source","q",("byte",0,1,1)]==F(1,2)
assert E.event(((2,"stop",b"\1"),),equalities=((2,3),))==F(1,4)
S0=SourceBank(tuple((R0,1,False,"bits")for _ in range(3)))
SAT=Flow(S0,True).call(Pnot,0,(0,),3,"not").call(Pnot,0,(1,),4,"not").call(Por,0,(0,4),5,"or").call(Por,0,(1,2),6,"or").call(Por,0,(3,2),7,"or").call(Pand,0,(5,6),8,"and").call(Pand,0,(8,7),9,"and")
ptrue=F(sum((x or not y)and(y or z)and(not x or z)for x,y,z in product(range(2),repeat=3)),8)
assert SAT.mass(9,b"", "prefix")==1 and SAT.mass(9,b"\1","stop")==ptrue
# Portable complete model bank+parameter ties+call DAG+source layout,
# not a free external semantic structure. Runtime drops last-used handles.
calls=((0,0,(0,)),(0,0,(1,)),(2,0,(0,4)),(2,0,(1,2)),(2,0,(3,2)),(1,0,(5,6)),(1,0,(8,7)))
G0=GraphPlan((R0,),(Pnot,Pand,Por),((0,1,False),)*3,calls,(9,))
G1=GraphPlan.read(G0.cp);gm=Meter();GF=G1.run(True,gm,100)
assert GF.mass(9,b"\1","stop")==ptrue
assert all(tuple(k for k,v in A)==(9,)for p,A,D in GF.terms)
assert G1.run(True,liveness=False).mass(9,b"\1","stop")==ptrue
print(json.dumps(dict(word_cp=len(W.pack()),two_state_cp=len(M.pack()),alias_terms=len(alias.terms),independent_terms=len(ind.terms),mixture_terms=len(blend.terms),runtime_counts=dict(run.meter.count),regular_counts=dict(me.count),long_event="1/16",long_expected_bytes="3",joint_alias_off_diagonal="0",joint_independent_off_diagonal="1/16",latent_joint="1/2",lazy_initial_profiles=1,lazy_demanded_profiles=JL.meter.count['source_profile_births'],eager_profile_product=6**10,sat_true=str(ptrue),independent_word_equality='1/2',complete_graph_cp=len(G0.cp),graph_calls=gm.count['graph_calls'],boolean_program_cp=sum(len(x.cp)for x in (Pnot,Pand,Por)),seconds=perf_counter()-t0)))
