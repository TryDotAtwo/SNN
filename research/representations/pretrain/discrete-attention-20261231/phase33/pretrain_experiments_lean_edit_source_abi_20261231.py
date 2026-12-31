"""Pure causal suffix-source and binary-tree wire ABI, shared with source_gate."""
import struct
FEATURES=('matched_source_suffix_length','successor_occurrences','distinct_successor_symbols','largest_successor_occurrence')
def suffix_source(x):
 x=x+b'\xfe';nxt=[{}];link=[-1];L=[0];occ=[0];last=0
 for c in x:
  u=len(nxt);nxt.append({});link.append(0);L.append(L[last]+1);occ.append(1);p=last
  while p>=0 and c not in nxt[p]:nxt[p][c]=u;p=link[p]
  if p>=0:
   q=nxt[p][c]
   if L[p]+1==L[q]:link[u]=q
   else:
    z=len(nxt);nxt.append(nxt[q].copy());link.append(link[q]);L.append(L[p]+1);occ.append(0)
    while p>=0 and nxt[p].get(c)==q:nxt[p][c]=z;p=link[p]
    link[q]=link[u]=z
  last=u
 for u in sorted(range(1,len(nxt)),key=lambda u:L[u],reverse=True):occ[link[u]]+=occ[u]
 return nxt,link,L,occ
class Source:
 def __init__(self,x):
  self.nxt,self.link,self.L,self.occ=suffix_source(x);self.state=self.size=0
 def info(self):
  n,l,L,o=self.nxt,self.link,self.L,self.occ;u=self.state
  while u and not n[u]:u=l[u]
  c={b:o[v]for b,v in n[u].items()};k=sum(c.values());assert k>0
  return (min(self.size,L[u]),k,len(c),max(c.values())),c
 def observe(self,c):
  n,l,L,o=self.nxt,self.link,self.L,self.occ
  while self.state and c not in n[self.state]:self.state=l[self.state];self.size=min(self.size,L[self.state])
  if c in n[self.state]:self.state=n[self.state][c];self.size+=1
  else:self.state=self.size=0
def uleb(x):
 assert x>=0;a=bytearray()
 while x>=128:a.append((x&127)|128);x>>=7
 a.append(x);return bytes(a)
def treewire(t):
 if len(t)==1:return bytes([0,t[0]])
 f,k,l,r=t;return bytes([f+1])+uleb(k)+treewire(l)+treewire(r)
def readtree(b,p=0):
 a=b[p];p+=1
 if a==0:return [b[p]],p+1
 assert 1<=a<=len(FEATURES);k=0;j=0
 while True:
  v=b[p];p+=1;k|=(v&127)<<j
  if v<128:break
  j+=7
 l,p=readtree(b,p);r,p=readtree(b,p);return [a-1,k,l,r],p
def readwire(p):
 b=p[:4]
 if b==b'RLP1':
  alpha,beta=p[4:6];n=struct.unpack_from('<I',p,6)[0];lit=p[10:];assert len(lit)==n
  return [alpha],beta,lit
 if b==b'RGT1':
  beta=p[4];n=struct.unpack_from('<I',p,5)[0];lit=p[9:9+n];t,z=readtree(p,9+n);assert z==len(p);return t,beta,lit
 raise ValueError('wire')
def wire(t,beta,lit):
 if len(t)==1:return b'RLP1'+bytes([t[0],beta])+struct.pack('<I',len(lit))+lit
 return b'RGT1'+bytes([beta])+struct.pack('<I',len(lit))+lit+treewire(t)
def gate(t,x):
 while len(t)>1:t=t[2]if x[t[0]]<t[1]else t[3]
 return int(t[0])
