"""Constructed full grouped controls only; no GraphLog/corpus access."""
from native_grouped_composition import *
from grouped_composition_learner import exact_laws,gain_bag
from random import Random
from time import perf_counter
import resource,json,sys

def models(C):
 S=tuple(('s'+str(i)).encode()for i in range(C));B=normalize(tuple(range(1,C+1)));R={}
 # Proper heterogeneous learned-row ABIs, not trained fixture semantics.
 for j in range(C):
  a=j;b=(3*j+1)%C;R[a,b]=(0,3,((7*j+2)%C,1+j%7))
 for j in range(min(4,C)):
  a=(3*j+1)%C;b=(5*j+2)%C;k=(C-1).bit_length()+1;v=[1]*C;v[(j+1)%C]+=(1<<k)-C
  R[a,b]=(1,k,tuple(v))
 M=Model(S,B,R);X=dict(R)
 key=next(p for p,z in R.items()if z[0]==0);a,b=key;old=R[key];X[key]=(0,old[1],(old[2][0],old[2][1]%((1<<old[1])-1)+1))
 Y=dict(X);Y[(0,0)]=(0,4,(C-1,9));Y.pop(next(p for p,z in R.items()if z[0]==1),None)
 Z=dict(Y);r=Y[key];Z[key]=(0,r[1]+1,(r[2][0],2*r[2][1])) # same law/physical code change
 return M,Model(S,B,X),Model(S,B,Y),Model(S,B,Z)
def fixture(C,N,oov=False):
 rng=Random(72);text=tuple(rng.randrange(C)for _ in range(C*4));D={}
 # Constructed shared substrings and mixtures of two path words, lengths
 # 2..10. Counts arbitrary opaque targets; no benchmark quality objective.
 for j in range(N):
  L=2+j%9;a=(j*7)%len(text);w=tuple(text[(a+i)%len(text)]for i in range(L));v=list(w)
  v[(j//9)%L]=(v[(j//9)%L]+1+(j//(9*L))%max(1,C-1))%C
  if oov and j%3==0:v[-1]=-17-j
  d=tuple(sorted(((w,1+j%3),(tuple(v),1+(j%2)))))
  c=D.setdefault(d,[0]*C);c[(j*11+3)%C]+=1+j%5;c[(j+1)%C]+=1
 return {d:tuple(c)for d,c in D.items()}
def mapref(D,Q):return sum(c[max(range(len(c)),key=lambda y:Q[d][y])]for d,c in D.items()),sum(map(sum,D.values()))
def score_encloses(R,z):
 # Exact powered factor comparison of the true log score against each
 # dyadic endpoint, without trusting floating logarithm.
 for a,side in ((z[0],1),(z[1],-1)):
  q=canonical(tuple((n,int(c*a.denominator))for n,c in R)+((2,-a.numerator),))
  s,_=certified_sign(q,float('inf'))
  assert s==0 or s==side,(s,side)
def check(L,M,D,Q0=None,P0=None,candidate=False):
 t=perf_counter();ok,st=L.run(M,candidate=candidate);assert ok,st;run=perf_counter()-t
 t=perf_counter();Q,info=L.laws(candidate);exp=perf_counter()-t
 q,tim=exact_laws(M,D);assert Q==q
 assert L.map(candidate)==mapref(D,q)
 t=perf_counter();sc,ss=L.score(candidate=candidate,relative=candidate);scoretime=perf_counter()-t
 if candidate:
  old=P0;bag=gain_bag(D,q,Q0,len(M.wire())-len(old.wire()))
 else:
  base={d:(F(1),)*len(c)for d,c in D.items()};bag=gain_bag(D,q,base,len(M.wire()))
 assert sc is not None
 score_encloses(bag,sc)
 return Q,dict(run=st,run_seconds=run,full_export_seconds=exp,export=info,score=ss,
   score_seconds=scoretime,score_interval=list(map(str,sc)),reference_seconds=tim['seconds'])
def run(path):
 start=perf_counter();lib=NativeLib(path)
 # One small exact OOV/candidate/commit/zero/adapter control; one fuller
 # constructed matched workload to decide price of repeated grouped scoring.
 M,A,B,Z=models(4);D=fixture(4,13,True);L=GroupedNative(lib,D,M,common_k=8,memory=64<<20,
    table_memory=1<<18,table_seconds=2.,fee_bound=max(map(lambda m:len(m.wire()),(M,A,B,Z))))
 x,s0=check(L,M,D)
 y,s1=check(L,A,D,x,M,True)
 z,s2=check(L,B,D,x,M,True)
 # Explicit state switch test after parity; not a training acceptance.
 L.commit();assert L.laws()[0]==z
 w,s3=check(L,Z,D,z,B,True);assert w==z and s3['run']['reused']==L.plan['nodes']
 F0=LawAdapter(lambda m:m.wire(),decode,lambda m:m.rows.keys())
 P=GroupedNative(lib,D,Z,common_k=8,memory=64<<20,adapter=F0)
 ok,st=P.run(Z,candidate=False);assert ok and P.laws()[0]==w
 P.close();small=dict(plan=L.stats,runs=[s0,s1,s2,s3],adapter=True)
 L.close()
 # Full constructed workload shape like prior aggregate C=20,length2..10,
 # but no real relation words/labels inspected. Matched baseline+single
 # sparse row candidate+multirow edit. Full reference controls and price.
 M,A,B,Z=models(20);D=fixture(20,193,False);q=perf_counter()
 L=GroupedNative(lib,D,M,common_k=8,memory=128<<20,table_memory=1<<18,table_seconds=2.,
     fee_bound=max(len(m.wire())for m in (M,A,B)));prep=perf_counter()-q
 x,t0=check(L,M,D);y,t1=check(L,A,D,x,M,True);z,t2=check(L,B,D,x,M,True)
 full=dict(prepare_seconds=prep,plan=L.stats,runs=[t0,t1,t2],
    matched_native_score_path_seconds=prep+sum(t['run_seconds']+t['score_seconds']for t in (t0,t1,t2)),
    reference_chart_seconds=sum(t['reference_seconds']for t in (t0,t1,t2)),
    utility='native exact directed paid interval+MAP; reference exact full laws (separate full export/verification)')
 L.close()
 # Exact resource and wide denominator routes must refuse rather than guess.
 refuses=0
 try:GroupedNative(lib,D,M,common_k=8,memory=1)
 except NativeRefusal:refuses+=1
 try:GroupedNative(lib,D,M,common_k=63,memory=128<<20)
 except NativeRefusal:refuses+=1
 assert refuses==2
 return dict(status='PASS',small=small,full=full,refusals=refuses,
   seconds=perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),sort_keys=True,default=str))

