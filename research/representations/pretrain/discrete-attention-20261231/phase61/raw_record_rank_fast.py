"""Exact Fenwick multiset rank/unrank for existing RSC1 physical code.
Same canonical bytes, no new grammar/selection. O(n log V) count lookup
rather than scanning all V symbols at each position; integer limbs charged.
"""
from collections import Counter
from raw_record_schema import multinomial,stream_header,readfield,put,get
class Fenwick:
 def __init__(self,a):
  self.n=len(a);self.t=[0]*(self.n+1)
  for i,x in enumerate(a):self.add(i,x)
 def add(self,i,x):
  i+=1
  while i<=self.n:self.t[i]+=x;i+=i&-i
 def prefix(self,i):
  # sum indices < i
  x=0
  while i:x+=self.t[i];i-=i&-i
  return x
 def select(self,k):
  # one-based cumulative count, return zero-based symbol.
  assert 1<=k<=self.prefix(self.n);i=0;bit=1<<(self.n.bit_length()-1)
  while bit:
   j=i+bit
   if j<=self.n and self.t[j]<k:i=j;k-=self.t[j]
   bit>>=1
  return i
def rank_stream(X):
 C=Counter(X);S=sorted(C);I={s:i for i,s in enumerate(S)};c=[C[s]for s in S];T=Fenwick(c);M=multinomial(c);size=((M-1).bit_length()+7)//8;n=len(X);r=0
 for x in X:
  j=I[x];p=T.prefix(j);r+=M*p//n;M=M*c[j]//n;c[j]-=1;T.add(j,-1);n-=1
 return stream_header(C)+r.to_bytes(size,'big')
def decode_stream(z,p):
 m,p=get(z,p);S=[];c=[]
 for _ in range(m):x,p=readfield(z,p);n,p=get(z,p);assert n>0;S.append(x);c.append(n)
 assert S==sorted(set(S));n=sum(c);M=multinomial(c);size=((M-1).bit_length()+7)//8;assert p+size<=len(z);r=int.from_bytes(z[p:p+size],'big');p+=size;assert r<M;T=Fenwick(c);X=[]
 while n:
  j=T.select(r*n//M+1);q=M*T.prefix(j)//n;r-=q;M=M*c[j]//n;assert 0<=r<M;c[j]-=1;T.add(j,-1);n-=1;X.append(S[j])
 return X,p
if __name__=='__main__':
 from raw_record_schema import rank_stream as old,decode_stream as oldread
 from random import Random
 r=Random(17)
 D=[[],[b'a'],[b'a']*10]+[[bytes([r.randrange(k)])for _ in range(n)]for n,k in [(30,3),(100,17),(300,100)]]
 for X in D:
  z=rank_stream(X);assert z==old(X) and decode_stream(z,0)==(X,len(z)) and oldread(z,0)==(X,len(z))
 print(dict(status='PASS',exact_byte_equivalent_controls=len(D)))
