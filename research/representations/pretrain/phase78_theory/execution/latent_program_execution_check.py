"""Constructed LVM graph parity and whole matched price; no corpus."""
import json,resource,time,sys,itertools,hashlib
from fractions import Fraction as F
from latent_program import Program,PMenu,PChart,Ins,HALT,READ_F,READ_B,SEEK_F,SEEK_B,EMIT,LAST,JUMP,DEFAULT,BOS
from latent_program_execution import Graph,Native,Adaptive,Refuse,PackedEndpoints,EndpointBank

def fixture():
 # Generic finite byte VM with two captures, branch, fallback, silent and
 # output instructions. No supplied answer semantics or arithmetic type.
 A=Ins(HALT);B=Ins(READ_F,0,1);C=Ins(READ_B,1,2);D=Ins(SEEK_B,1,2)
 E=Ins(LAST,0,0);F0=Ins(EMIT,ord("x"),3);G=Ins(JUMP,0,0)
 H=Ins(SEEK_F,0,1);J=Ins(READ_B,0,2);Z=Ins(EMIT,ord("y"),0)
 def row(*a):return tuple(sorted(a))
 keys=((0,DEFAULT),(1,DEFAULT),(2,DEFAULT),(3,DEFAULT),(0,BOS))
 options={
 keys[0]:(row((A,2),(B,4),(D,2)),row((B,6),(D,2)),row((A,1),(C,3),(H,4))),
 keys[1]:(row((E,4),(F0,2),(J,2)),row((E,6),(F0,2)),row((A,4),(J,4))),
 keys[2]:(row((E,4),(Z,4)),row((E,8)),row((A,4),(Z,4))),
 keys[3]:(row((A,4),(G,4)),row((A,8)),row((Z,4),(G,4))),
 keys[4]:(row((B,4),(D,4)),row((B,8)),row((D,8)))}
 P=Program(4,2,3,6,(0,0),ord("z"),(0,1),{k:v[0]for k,v in options.items()})
 M=PMenu(P,options)
 return P,M,options

def charts(P,M,n=24):
 # Distinct captures, two roots, variable query length, exact unequal
 # nonzero endpoint payoffs. Middle bytes genuinely differ; some reachable
 # behaviors differ. Many downstream pure graphs nevertheless coincide.
 out=[]
 for i in range(n):
  c=(bytes((ord("a")+i%3,ord("b")+i%2,ord("a")+i%5,ord("x")))+bytes(range(i, i+4)),
     bytes((ord("y"),ord("b")+i%3,i,ord("z"))))
  w=(b"ax",b"by",b"zy",b"x",b"ab",b"y")[i%6]
  if i%5==0:out.append(PChart(M,c,i%2,w,stop=True))
  else:out.append(PChart(M,c,i%2,w,payoff=tuple(F((j+i%3)%4,3+(i%2)*2)for j in range(len(w)+1))))
 return out

def run(lib):
 t=time.monotonic();P,M,O=fixture();a=time.monotonic();CA=charts(P,M);b=time.monotonic()
 cases=[]
 for i in range(8):
  R={k:options[(i//(j+1)+j)%len(options)]for j,(k,options)in enumerate(O.items())}
  cases.append((R,False,i%3==0))
 # One local adaptive bound and original cache return after refusal.
 cases+= [({k:None if j%2 else O[k][0]for j,k in enumerate(P.keys)},True,False),
           (P.rows,False,True)]
 d=time.monotonic();want=[]
 for R,U,C in cases:
  rr={k:(M.rows[k]if R[k]is None else (R[k],))for k in P.keys}
  want.append(tuple(c.upper(rr)if U else c.value(R)for c in CA))
 e=time.monotonic()
 # Same PChart preparation already charged in both direct and native.
 graph=Graph(M,CA);f=time.monotonic()
 N=Native(graph,lib,1<<27,1<<18);g=time.monotonic();stats=[];got=[]
 for R,U,C in cases:
  x,s=N.run(graph.choice(R,U),commit=C);got.append(x);stats.append(s)
 h=time.monotonic()
 assert got==want
 for (R,U,C),x in zip(cases,want):assert graph.exact(graph.choice(R,U))==x
 # Validate upper across every actual row choice for one chart (not a new
 # data experiment): finite menu tied candidates always <= local upper.
 upper=CA[0].upper()
 for rows in itertools.product(*(M.rows[k]for k in P.keys)):
  assert CA[0].value(dict(zip(P.keys,rows)))<=upper
 N.close()
 # Actual resource route and refusal return same scalar laws.
 A=Adaptive(M,CA,len(cases),lib,1<<27,1<<18)
 z,s=A.score(cases[0][0]);assert z==want[0]
 if A.native:A.native.close()
 B=Adaptive(M,CA,len(cases),lib,64,1<<18)
 z2,s2=B.score(cases[0][0]);assert z2==want[0] and s2["route"]=="direct"
 C2=Adaptive(M,CA,1,lib,1<<27,1<<18)
 z3,s3=C2.score(cases[0][0]);assert z3==want[0] and s3["route"]=="direct"
 # Separate endpoint consumer: one simultaneous exact integer field
 # pack, checked against existing single-pass forward endpoint evaluator.
 EC=[x for x in CA if not x.stop];ER=[cases[0][0],cases[-1][0]]
 p0=time.monotonic();EA=[tuple(x.endpoint_vector(R)for x in EC)for R in ER];p1=time.monotonic()
 EP=PackedEndpoints(M,EC,lib,1<<27,1<<18);p2=time.monotonic()
 EPgot=[EP.score(R,commit=True)for R in ER];p3=time.monotonic()
 assert [x for x,s in EPgot]==EA
 EP.close()
 plan=graph.plan(len(cases))
 return dict(checks=len(cases)*len(CA),actual_row_menu=[len(M.rows[k])for k in P.keys],
    source_menu_bytes=len(P.cp),chart_prepare_seconds=b-a,fixture_seconds=a-t,
    direct_candidate_seconds=e-d,graph_prepare_seconds=f-e,native_prepare_seconds=g-f,
    native_candidate_seconds=h-g,matched_direct_total=e-t,matched_native_total=(d-t)+(h-e),
    route=s["route"],refusal_route=s2["route"],one_query_route=s3["route"],plan=plan,
    native_stats=stats,endpoint_checks=len(EC)*len(ER),endpoint_direct_seconds=p1-p0,
    endpoint_prepare_seconds=p2-p1,endpoint_native_seconds=p3-p2,endpoint_stats=[s for x,s in EPgot],peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    complete_control_seconds=time.monotonic()-t)

if __name__=="__main__":print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else "./liblatent_program_execution.so"),sort_keys=True))
