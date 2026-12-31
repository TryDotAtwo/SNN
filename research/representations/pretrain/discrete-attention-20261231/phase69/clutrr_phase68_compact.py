"""Lossless actual portable categorical row/word-bank representation
selector. No learned-law change, no raw reread on codec selection."""
from math import comb
from clutrr_phase68_heads import Head,leafwire
from clutrr_phase68_schema import Schema
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield

def rankcomp(a):
 n=sum(a);k=len(a)-1;t=0;r=0
 for i,x in enumerate(a[:-1]):t+=x;r+=comb(t+i,i+1)
 assert 0<=r<comb(n+k,k);return n,r

def unrankcomp(C,N,r):
 k=C-1;hi=N+k;assert 0<=r<comb(hi,k);p=[]
 for j in range(k,0,-1):
  l=j-1;h=hi-1
  while l<h:
   m=(l+h+1)//2
   if comb(m,j)<=r:l=m
   else:h=m-1
  p.append(l);r-=comb(l,j);hi=l
 assert not r;P=list(reversed(p));A=[];last=-1
 for x in P:A.append(x-last-1);last=x
 A.append(N+k-last-1);assert sum(A)==N and len(A)==C;return tuple(A)
def rowwire(a):
 a=tuple(a);N,r=rankcomp(a);n=(comb(N+len(a)-1,len(a)-1)-1).bit_length();k=(n+7)//8;dense=b'\x02'+put(N)+r.to_bytes(k,'little');sparse=leafwire(a);return min((dense,sparse),key=lambda z:(len(z),z))
def treewire(T):
 if T[0]==0:return rowwire(T[1])
 return b'\x01'+field(T[1])+treewire(T[2])+treewire(T[3])
def treeread(z,p,C):
 k=z[p];p+=1
 if k==0:
  n,p=get(z,p);a=[0]*C;last=-1
  for _ in range(n):j,p=get(z,p);c,p=get(z,p);assert last<j<C and c>0;a[j]=c;last=j
  return(0,tuple(a)),p
 if k==2:
  n,p=get(z,p);size=(comb(n+C-1,C-1)-1).bit_length();k=(size+7)//8;assert p+k<=len(z);r=int.from_bytes(z[p:p+k],'little');return(0,unrankcomp(C,n,r)),p+k
 assert k==1;f,p=readfield(z,p);a,p=treeread(z,p,C);b,p=treeread(z,p,C);return(1,f,a,b),p

def common_suffix(A):
 p=A[0][::-1];n=len(p)
 for a in A[1:]:
  q=a[::-1];j=0
  while j<min(n,len(q))and p[j]==q[j]:j+=1
  n=j
 return p[:n][::-1]
def front(A):
 w=bytearray();prev=b''
 for a in A:
  k=0
  while k<min(len(prev),len(a))and prev[k]==a[k]:k+=1
  w+=put(k)+field(a[k:]);prev=a
 return bytes(w)
def bankwire(A):
 s=common_suffix(A);B=b'\x00'+put(len(A))+b''.join(field(a)for a in A);C=b'\x01'+put(len(A))+front(A);D=b'\x02'+put(len(A))+field(s)+front(tuple(a[:-len(s)]if s else a for a in A));return min((B,C,D),key=lambda z:(len(z),z))
def bankread(z):
 k=z[0];n,p=get(z,1);A=[];s=b'';last=b''
 if k==2:s,p=readfield(z,p)
 for _ in range(n):
  if k==0:a,p=readfield(z,p)
  else:
   j,p=get(z,p);q,p=readfield(z,p);assert j<=len(last);a=last[:j]+q;last=a
  A.append(a+s)
 A=tuple(A);assert p==len(z)and bankwire(A)==z;return A
class Compact(Head):
 def wire(self):return b'CLX1'+field(self.base)+field(self.schema.wire())+field(bankwire(self.A))+bytes([{'global':0,'bag':1,'path':2}[self.mode]])+field(treewire(self.T))+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'CLX1';B,p=readfield(z,4);s,p=readfield(z,p);A,p=readfield(z,p);A=bankread(A);m=('global','bag','path')[z[p]];v,p=readfield(z,p+1);T,k=treeread(v,0,len(A));assert k==len(v);a,p=get(z,p);b,p=get(z,p);X=cls(B,Schema.read(s),A,m,T,(a,b));assert p==len(z)and X.wire()==z;return X
 @classmethod
 def from_head(cls,M):return cls(M.base,M.schema,M.A,M.mode,M.T,M.gate)
if __name__=='__main__':
 from itertools import product
 for C in range(1,6):
  for a in product(range(4),repeat=C):
   N,r=rankcomp(a);assert unrankcomp(C,N,r)==a;z=rowwire(a);q,p=treeread(z,0,C);assert p==len(z)and q==(0,a)
 print('PASS exact row representation controls')
