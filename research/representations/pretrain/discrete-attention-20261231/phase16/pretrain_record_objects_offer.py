"""Self-contained trained raw field offer; no sports rules, WB counts or targets.
Input immutable OH1 program plus strictly observed raw bytes. At field start,
offer() -> (raw bytes | None, gate tickets in 0..255, delimiter tuple). Empty
byte-string is a genuine offered empty field. Between starts offer() returns
None; pending() returns (whole_atom, tickets, observed_length, matches_so_far).
It is the caller's responsibility to assign a proper terminating delimiter law.
"""
from collections import defaultdict,Counter
class Offer:
 def __init__(self,wire):
  r=memoryview(wire);i=0
  def take(n):
   nonlocal i
   if i+n>len(r):raise ValueError('truncated')
   b=bytes(r[i:i+n]);i+=n;return b
  def vi():
   u=n=0
   while True:
    c=take(1)[0];u|=(c&127)<<n
    if c<128:return u
    n+=7
  if take(3)!=b'OH1':raise ValueError('header')
  self.sep=take(1)[0]
  if self.sep==10:raise ValueError('separator is LF')
  self.tags={take(vi()):j+3 for j in range(vi())};self.delimiters=(self.sep,10)
  if take(3)!=b'RO1':raise ValueError('native head')
  self.head={};self.writers=defaultdict(dict);self.depth=0
  for _ in range(vi()):
   k=(vi(),vi());o=take(1)[0]
   if o>5:raise ValueError('opcode')
   p=(o,)+tuple(vi() for _ in range((1,2,2,4,4,1)[o]));j=take(1)[0]
   if k in self.head or not j:raise ValueError('invalid row')
   self.head[k]=p,j
   if o==0:self.depth=max(self.depth,1+p[1])
   if o in (1,2,3,4):
    s=p[1];rel=(None,p[2]) if o<=2 else (p[2],p[3])
    self.writers[s][rel]=self.writers[s].get(rel,False) or o in (2,4)
  if i!=len(r):raise ValueError('trailing')
  self.reset()
 def reset(self):
  self.simple={};self.keyed={};self.row=[];self.word=bytearray();self.tail=[];self.nfields=0;self._start()
 def _start(self):
  r=self.row;ctx=(self.tags.get(r[0],1) if r else 2,len(r));p,j=self.head.get(ctx,(None,0));v=None;c=None
  if p is not None:
   o,*z=p
   if o==0 and z[0]<len(self.tail):v=self.tail[(self.nfields-1-z[0])%self.depth]
   elif o==5 and z[0]<len(r):v=r[z[0]]
   elif o in (1,2):c=self.simple.get((z[0],z[1]))
   elif o in (3,4) and z[3]<len(r):c=self.keyed.get((z[0],z[1],z[2],r[z[3]]))
   if c is not None:v=c[1] if o in (2,4) else c[0]
  self.atom=v;self.tickets=j if v is not None else 0;self.alive=v is not None
 def offer(self):
  return (self.atom,self.tickets,self.delimiters) if not self.word else None
 def pending(self):return self.atom,self.tickets,len(self.word),self.alive
 def _update(self):
  r=self.row;L=len(r)
  for tag in (0,self.tags.get(r[0],1)):
   for (a,j),mode in self.writers.get(tag,{}).items():
    if j>=L or (a is not None and a>=L):continue
    if a is None:t=self.simple;k=tag,j
    else:t=self.keyed;k=tag,a,j,r[a]
    c=t.get(k);x=r[j]
    if c is None:c=t[k]=[None,None,Counter() if mode else None]
    c[0]=x
    if mode:
     C=c[2];C[x]+=1;m=c[1]
     if m is None or C[x]>C[m] or C[x]==C[m] and x<m:c[1]=x
 def observe(self,x):
  if not 0<=x<256:raise ValueError('not a byte')
  if x not in self.delimiters:
   i=len(self.word);self.alive=self.alive and i<len(self.atom) and x==self.atom[i]
   self.word.append(x);return
  v=bytes(self.word);self.word.clear()
  if self.depth:
   if len(self.tail)<self.depth:self.tail.append(v)
   else:self.tail[self.nfields%self.depth]=v
  self.nfields+=1;self.row.append(v)
  if x==10:self._update();self.row=[]
  self._start()
