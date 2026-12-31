
from random import Random
rng=Random(72);checked=0;maxratio=0
for k in range(80):
 n=rng.randrange(1,7);names=tuple(range(n));AA=[{j:F(rng.randrange(1,5)) for j in range(n) if rng.randrange(3)==0} for i in range(n)];d=[sum(r.values())+rng.randrange(2) for r in AA]
 sig=F(rng.randrange(4),4);U=tuple({i:1/F(v)} if v else {} for i,v in enumerate(d));S=tuple({i:F(1)} for i in range(n));K=tuple(tuple(sig*AA[i].get(j,0) for j in range(n)) for i in range(n))
 G=tuple(tuple(F(i==j)/d[i] if d[i] else F(0) for j in range(n)) for i in range(n))
 T=mm(inverse(tuple(tuple(F(i==j)-x for j,x in enumerate(row)) for i,row in enumerate(mm(K,G)))),K)
 B=Boundary(U,S,T);P=tuple(tuple(F(i==j)-(sig*AA[i].get(j,0)/d[i] if d[i] else 0) for j in range(n)) for i in range(n));N=inverse(P)
 def h(s,t):return N[s][t]/N[t][t] if s<n and t<n else F(s==t)
 a=rng.randrange(1,5);b=rng.randrange(1,5);L=[{i:F(rng.randrange(1,5)) for i in range(n+2) if rng.randrange(3)==0} for _ in range(a)];R=[{i:F(rng.randrange(1,5)) for i in range(n+2) if rng.randrange(3)==0} for _ in range(b)];M={(i,j):F(rng.randrange(1,5)) for i in range(a) for j in range(b) if rng.randrange(3)==0};D={n+1:F(1)}
 Z=sum(D.values())+sum(v*sum(L[i].values())*sum(R[j].values()) for (i,j),v in M.items())+1
 J=EndpointLaw(D,L,M,R,Z);pairs=J.pairs();expect=sum(v*h(s,t) for (s,t),v in pairs.items())
 assert J.total==sum(pairs.values());assert J.diagmass()==sum(v for (s,t),v in pairs.items() if s==t)
 lo,hi=J.bounds(set(names),sigma=sig);assert lo<=expect<=hi
 for route in ('direct','fold_left','fold_right','right_apply','left_apply','auto'):
  z=B.hit(J,route);assert z['hit']==expect,(k,route,z,expect);checked+=1
 for route in ('cache','batch','auto'):
  z=scc_joint(names,AA,d,J,sig,mode=route);assert z['hit']==expect,(k,route,z,expect);checked+=1
 K=B.credits(J,[(i,j) for i in range(a) for j in range(b)])
 assert all(v==sum(x*y*h(s,t) for s,x in L[i].items() for t,y in R[j].items()) for (i,j),v in K['middle'].items())
 assert all(v==sum(w*y*h(s,t) for (ii,j),w in M.items() if ii==i for t,y in R[j].items()) for (i,s),v in K['left'].items())
 assert all(v==sum(w*x*h(s,t) for (i,jj),w in M.items() if jj==j for s,x in L[i].items()) for (j,t),v in K['right'].items())
 assert J.probability(expect,F(1),F(0),F(0))+J.probability(expect,F(0),F(1),F(1))==1
 checked+=4
print('joint arbitrary graph controls PASS',checked)

