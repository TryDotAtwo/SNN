"""All observed query-span matches and abstract partition roles.
No fixed ngram limit or semantic question vocabulary; input-derived source.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from random import Random
import re,time,json
TOK=re.compile(r'\w+',re.UNICODE)
def terms(s):return tuple(TOK.findall(s.decode('utf-8','replace').casefold()))
@dataclass
class Span:
 start:int
 end:int
 cells:tuple
 features:tuple

def spans(query,values,rows,cols,header):
 """Return all contiguous query spans having an exact token match to a value.
 Each occurrence is distinct position, all matching values are aliased. A
 declared default span represents no matched evidence and covers full domain.
 """
 q=terms(query);V=[terms(x)for x in values];J=defaultdict(list)
 for j,v in enumerate(V):
  for k,x in enumerate(v):J[x].append((j,k))
 M=defaultdict(set)
 for i,x in enumerate(q):
  for j,k in J.get(x,()):
   v=V[j];n=0
   while i+n<len(q) and k+n<len(v)and q[i+n]==v[k+n]:n+=1;M[(i,i+n)].add(j)
 Z=[]
 for (a,b),s in sorted(M.items()):
  c=tuple(sorted(s));f=(b-a,a,len(q)-b,len(c),len({rows[i]for i in c}),len({cols[i]for i in c}),sum(header[i]for i in c),sum(not header[i]for i in c),sum(V[i]==q[a:b]for i in c))
  Z.append(Span(a,b,c,f))
 return [Span(0,0,(),(0,)*9)]+Z

def role_sets(spans,rows,cols,header):
 R=len(set(rows));C=len(set(cols));body=tuple(sorted(set(rows[i]for i,h in enumerate(header)if not h)))or tuple(range(R));allR=tuple(range(R));allC=tuple(range(C))
 # Observable partition roles, not a designated entity/attribute query syntax.
 out=[]
 for s in spans:
  r=tuple(sorted({rows[i]for i in s.cells}));rb=tuple(sorted({rows[i]for i in s.cells if not header[i]}));c=tuple(sorted({cols[i]for i in s.cells}));ch=tuple(sorted({cols[i]for i in s.cells if header[i]}))
  out.append((r or allR,rb or body,c or allC,ch or allC))
 return out

def exact_pointer(spans,sets,role,theta,R,C):
 e=[sum(x*y for x,y in zip(s.features,theta))for s in spans];m=min(e);a=[1<<(x-m)for x in e];z=sum(a);n=R if role<2 else C;P=[Q(0)]*n;card=defaultdict(Q);first=[Q(0)]*n;last=[Q(0)]*n
 for i,w in enumerate(a):
  ss=sets[i][role];p=Q(w,z);card[len(ss)]+=p;first[min(ss)]+=p;last[max(ss)]+=p
  for j in ss:P[j]+=p/len(ss)
 assert sum(P)==sum(first)==sum(last)==sum(card.values())==1
 return P,dict(card),first,last

def exact_output(query,values,R,C,headers,theta,program):
 rows=[i//C for i in range(R*C)];cols=[i%C for i in range(R*C)];S=spans(query,values,rows,cols,headers);X=role_sets(S,rows,cols,headers);r,c,em=program;A=exact_pointer(S,X,r,theta[r],R,C);B=exact_pointer(S,X,c,theta[c],R,C);out=defaultdict(Q)
 if em==1:out.update({str(k).encode():v for k,v in A[1].items()})
 elif em==2:out.update({str(k).encode():v for k,v in B[1].items()})
 elif em==3:
  for n,p in A[1].items():
   for m,q in B[1].items():out[str(n*m).encode()]+=p*q
 else:
  a=A[2]if em==4 else A[3]if em==5 else A[0];b=B[2]if em==6 else B[3]if em==7 else B[0]
  for i,y in enumerate(values):out[y]+=a[rows[i]]*b[cols[i]]
 assert sum(out.values())==1;return dict(out)

def test():
 t=time.perf_counter();r=Random(187);N=0;K=0
 for j in range(160):
  R=r.randrange(1,6);C=r.randrange(1,5);q=[r.choice('abcde')for _ in range(r.randrange(1,12))];V=[[r.choice('abcdefgh')for _ in range(r.randrange(0,8))]for i in range(R*C)];raw=b' '.join(x.encode()for x in q);vals=[b' '.join(x.encode()for x in v)for v in V];rr=[i//C for i in range(R*C)];cc=[i%C for i in range(R*C)];h=[i<C for i in range(R*C)];S=spans(raw,vals,rr,cc,h);D={(s.start,s.end):s.cells for s in S[1:]};E={}
  for a in range(len(q)):
   for b in range(a+1,len(q)+1):
    x=tuple(q[a:b]);z=tuple(i for i,v in enumerate(V)if any(tuple(v[k:k+len(x)])==x for k in range(len(v)-len(x)+1)))
    if z:E[a,b]=z
  assert D==E;N+=len(E)
  th=[[r.randrange(-3,4)for j in range(9)]for k in range(4)]
  for em in range(8):assert sum(exact_output(raw,vals,R,C,h,th,(r.randrange(2),2+r.randrange(2),em)).values())==1;K+=1
 out=dict(exact_span_controls=N,proper_output_controls=K,seconds=time.perf_counter()-t,scope='constructed arbitrary token strings and rectangular records, no real task or training');open('native_span_roles_check.json','w').write(json.dumps(out,indent=2));print(out)
if __name__=='__main__':test()
