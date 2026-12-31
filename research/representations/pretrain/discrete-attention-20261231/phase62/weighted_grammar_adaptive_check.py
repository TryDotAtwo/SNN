from weighted_grammar_codec import *
from adaptive_grammar_codec import AdaptiveGrammar
from weighted_grammar_renewal import Grammar
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import subprocess,json

def ppm(w,i,d):
    # Independent rational full law with unlimited arena on tiny input.
    ans=[F(0)]*256;e=F(1);left=set(range(256))
    for k in range(min(i,d),-1,-1):
        h=w[i-k:i];C=Counter(w[j]for j in range(k,i)if w[j-k:j]==h and w[j]in left)
        if not C:continue
        n=sum(C.values());den=n+(0 if len(C)==len(left)else len(C))
        for b,c in C.items():ans[b]+=e*F(c,den)
        if len(C)==len(left):assert sum(ans)==1;return ans
        e*=F(len(C),den);left.difference_update(C)
    for b in left:ans[b]+=e/len(left)
    assert sum(ans)==1;return ans

def ref(w,D,A,Kc,ac,bc):
    C=len(A.W.model.symbols);X=tuple(A.types[b]for b in w);E=tuple(tuple(F(i==j)for j in range(C))for i in range(C));G=Grammar(A.W,E,(F(1,C),)*C,{k:F(v,sum(A.lengths.values()))for k,v in A.lengths.items()})
    P=[ppm(w,i,D)for i in range(len(w))];Q=[sum(p[b]for b in range(256)if A.types[b]==X[i])for i,p in enumerate(P)]
    N=len(w);a,b=A.gate;R=[F(1)]+[F(0)]*N;tail=F(0)
    for i in range(N):
      u=R[i]*F(a,a+b);v=R[i]*F(b,a+b)
      if not i or not bc:R[i+1]+=u
      else:
        spans=[w[j:j+k]for j in range(i)for k in range(1,min(Kc,i-j)+1)]
        R[i+1]+=u*F(ac,ac+bc)
        for s in spans:
          k=min(len(s),N-i)
          if s[:k]!=w[i:i+k]:continue
          p=u*F(bc,(ac+bc)*len(spans))
          for j in range(i,i+k):p/=P[j][w[j]]
          if k==len(s):R[i+k]+=p
          else:tail+=p
      for k,h in G.lengths.items():
        m=min(k,N-i);p=v*h*G.prefix(X[i:i+m],k)
        for j in range(i,i+m):p/=Q[j]
        if m==k:R[i+k]+=p
        else:tail+=p
    return R[-1]+tail

def val(m,e):return F(int(m))*F(2)**int(e)
n=0
with TemporaryDirectory()as td:
 p=Path(td)/'raw';z=Path(td)/'table'
 for C in (1,2,3):
  W=Weighted(Model(tuple(bytes([i])for i in range(C)),normalize(range(1,C+1)),{}if C<2 else{(0,1):(0,3,(1,5))}),{}if C<2 else{(0,1):2,(1,0):-1})
  A=AdaptiveGrammar(W,tuple(i%C for i in range(256)),{2:1,3:2},(3,2));data,_=A.compile(100000);z.write_bytes(data)
  for w in (b'abbaaab',b'aaaaaa',b'abcabcab',b'\x00\x01\xff\x00'):
   p.write_bytes(w)
   for d in (0,1,3):
    cap=12*(2+len(w)*(3*d+1))
    for bc in (0,1):
     R=[json.loads(x)for x in subprocess.check_output(['./weighted_grammar_adaptive',str(p),str(d),str(cap),'4','7',str(bc),'10',str(z)],text=True).splitlines()]
     r=R[-2];v=ref(w,d,A,4,7,bc)
     assert val(r['lo_m'],r['lo_e'])<=v<=val(r['hi_m'],r['hi_e']),(C,w,d,bc)
     n+=1
print(dict(status='PASS',exact_adaptive_type_and_copy_enclosures=n))
