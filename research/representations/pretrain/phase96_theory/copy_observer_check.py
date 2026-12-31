from copy_observer_equiv import *
from time import perf_counter
import json
t0=perf_counter()
# Genuine normalized rational posterior state vs odds representation.
# No linear automata assumption; equality needs an algebraic relation.
x=S.Symbol("x");o=S.Symbol("o")
p=lambda x:(1+2*x)/4
r=lambda o:(1+3*o)/(4*(1+o))
A=System((x,),(0,1),0,(S.Rational(1,3),),lambda c:{1:p(x),0:1-p(x)},lambda c,a:(0,((3*x/4)/p(x)if a else (x/4)/(1-p(x)),)))
C=System((o,),(0,1),0,(S.Rational(1,2),),lambda c:{1:r(o),0:1-r(o)},lambda c,a:(0,(o*3 if a else o/3,)))
B=Budget({"generators":20,"groebner_calls":20,"polynomial_degree":12})
R=compare(A,C,B,"ideal")
assert R["status"]=="equivalent"and R["certificate"].closed
for z in (S.Rational(1,5),S.Rational(4,7),S.Rational(9,10)):
 assert R["certificate"].equivalent((z,z/(1-z)))and not R["certificate"].equivalent((z,1+z/(1-z)))
# Same immediate normalized output but a different future transition
# requires pulling back actual word discrepancy, not one-step equality.
D=System((o,),(0,1),0,(S.Rational(1,2),),lambda c:{1:r(o),0:1-r(o)},lambda c,a:(0,(o*2 if a else o/2,)))
RD=compare(A,D,Budget({"generators":20,"groebner_calls":20}),"ideal")
assert RD["status"]=="different"
ww,k=RD["witness"];assert ww and evaluate(A,ww)[2][k]!=evaluate(D,ww)[2][k]
# Symbolic entire parameter template: no finite ticket grid. An unknown
# additive parameter is a register with identity update, panel universal.
z,t=S.symbols("z t")
def template():
 return System((z,t),(0,1),0,None,lambda c:{1:z/(1+z),0:1/(1+z)},lambda c,a:(0,(z+t,t)))
P=compare(template(),template(),Budget({"generators":20}),"span",early=False)
assert P["status"]=="predicate"and P["certificate"].closed
assert P["certificate"].equivalent((1,7,1,7))
assert not P["certificate"].equivalent((1,7,1,8))
assert max(len(w)for w,k in P["certificate"].panel())==1
# Per-start strong certificate full byte alphabet, real PSK1 wire
# from the existing learner, no fitted data. Shared literal bank
# descriptor is charged identically (constructed exact IID ABI).
from positional_state_library import Library
from positional_state_learning import StateModel
from donor_key_structure import Model
M0=Model(b"IID1"+bytes([1])*256,2,(1,1))
M1=StateModel(M0,Library(2,(1,0),()))
M2=StateModel(M0,Library(1,(0,),()))
old=Copy.psk(M1,range(256),(S.Rational(1,256),)*256);new=Copy.psk(M2,range(256),(S.Rational(1,256),)*256)
E=certify(old,new)
assert E["status"]=="equivalent"and E["route"]=="deck"
S0=shortest_equivalent(M1,(M2,),lambda m:Copy.psk(m,range(256),(S.Rational(1,256),)*256))
assert S0["model"]==M2 and S0["minimum"] and S0["bytes"]<len(M1.wire())
# Actual raw bounded-COPY observer, rank-one nonuniform donor columns
# (positive projective rows), direct and rank moment exact. Forward law
# independent enumeration includes strict terminal prefix censor.
K=2;alphabet=(0,1);base=(S.Rational(1,3),S.Rational(2,3));key=Key(alphabet,((1,0),(0,1)),((1,2),(2,4)));M=Copy(key,K,base,2,1)
A0=M.compile("raw","direct");A1=M.compile("raw","rank")
def forward(w):
 q=[0]
 for c in w:q.append(key.step(q[-1],c))
 n=len(w);F=[S.S(0)]*(n+1);F[0]=S.S(1)
 for i in range(n):
  F[i+1]+=F[i]*base[w[i]]*(S.Rational(2,3)if i else 1)
  if not i:continue
  d=sum(key.W[q[i]][q[j]]*min(K,i-j)for j in range(i))
  for j in range(i):
   for l in range(1,min(K,i-j)+1):
    m=min(l,n-i)
    if w[j:j+m]==w[i:i+m]:F[i+m]+=F[i]*key.W[q[i]][q[j]]/(3*d)
 return F[n]
w=(0,1,0,0,1,0);v=S.S(1);c,z=A0.c0,A0.initial;d,y=A1.c0,A1.initial;checks=0
for i,a in enumerate(w):
 p0=evaluate(A0,start=(c,z))[2];p1=evaluate(A1,start=(d,y))[2]
 assert p0==p1 and sum(p0.values())==1
 v*=p0[a];assert v==forward(w[:i+1]);checks+=1
 c,z,_=evaluate(A0,(a,),start=(c,z));d,y,_=evaluate(A1,(a,),start=(d,y))
# Exact launch equality by affine span also possible with different
# complete-arm priors on a one-symbol alphabet: stronger deck
# equality fails for the key, but all K1 output words identical.
# This is a boundary control (not an empirical success).
k0=Key((0,),((1,),(0,)),((1,2),(3,1)));k1=Key((0,),((0,),),((1,),))
N0=Copy(k0,1,(1,),1,1);N1=Copy(k1,1,(1,),1,1);et=certify(N0,N1,Budget({"generators":50}))
assert et["status"]=="equivalent"and et["route"]=="launch"
# Actual binary raw discrepancy on same complete positive COPY model
# with a different directional kernel, K=1. Full ideal fallback.
k0=Key((0,1),((1,1),(0,0)),((1,4),(2,1)));k1=Key((0,1),((0,0),),((1,),))
N0=Copy(k0,1,(S.Rational(1,2),)*2,1,1);N1=Copy(k1,1,(S.Rational(1,2),)*2,1,1)
U=certify(N0,N1,Budget({"generators":200,"groebner_calls":200,"polynomial_degree":20,"controls":20}))
assert U["status"]=="different"and U["route"]=="raw"
w,k=U["witness"];assert evaluate(N0.compile(),w)[2][k]!=evaluate(N1.compile(),w)[2][k]
# Named cap refusal cannot certify same law.
assert compare(A,C,Budget({"generators":0}),"ideal")["status"]=="unresolved"
print(json.dumps(dict(odds_resource=R["resource"],future_witness=[list(ww),k],template_panel=[(list(w),str(y))for w,y in P["certificate"].panel()],fullbyte_deck=E["resource"],old_wire=len(M1.wire()),new_wire=len(M2.wire()),minimum_in_menu=S0["minimum"],histogram_bits_binary1000=histogram_bits(1000,2),direct_shape=M.shape("direct"),rank_shape=M.shape("rank"),direct_bits_at1000=M.state_bound(1000,"direct"),rank_bits_at1000=M.state_bound(1000,"rank"),raw_prefix_checks=checks,launch_route=et["route"],raw_route=U["route"],raw_witness=[list(w),k],raw_resource=U["resource"],seconds=perf_counter()-t0)))
