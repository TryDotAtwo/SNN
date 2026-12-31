"""Source-only positional numeral syntax hypotheses from raw Q/A bytes.
No supplied numeral values, arithmetic operation names or generator.
"""
from pathlib import Path
from collections import Counter,defaultdict
from dataclasses import dataclass
from time import perf_counter
import json
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
SEP=b'\xff' # internal template token, escaped in wire; never raw learned digit
@dataclass(frozen=True)
class Num:
 digits:tuple
 point:int # split before digit at this index, integer part length
 negative:bool
 def terms(self,reverse=False):
  D=self.digits[::-1]if reverse else self.digits;k=(len(D)if self.point==len(D)else len(D)-self.point)if reverse else self.point;s=-1 if self.negative else 1
  return tuple((x,k-i-1,s)for i,x in enumerate(D))
@dataclass(frozen=True)
class Grammar:
 D:tuple
 sign:int|None
 point:int|None
 attach_mode:int=0 # 0 boundary preceding char non-digit,1 all adjacent
 def wire(self):
  assert len(self.D)>=2 and self.D==tuple(sorted(set(self.D)))and self.attach_mode in(0,1)and self.sign not in self.D and self.point not in self.D and (self.sign is None or self.point is None or self.sign!=self.point)
  return b'DMS1'+field(bytes(self.D))+field(bytes([self.sign])if self.sign is not None else b'')+field(bytes([self.point])if self.point is not None else b'')+bytes([self.attach_mode])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'DMS1';D,p=readfield(z,4);s,p=readfield(z,p);q,p=readfield(z,p);assert len(s)<=1 and len(q)<=1 and p+1==len(z);G=cls(tuple(D),s[0]if s else None,q[0]if q else None,z[p]);assert G.wire()==z;return G
 def parse_num(self,w):
  if not w:return None
  n=self.sign is not None and w[0]==self.sign
  if n:w=w[1:]
  if not w:return None
  k=len(w)
  if self.point is not None and self.point in w:
   if w.count(self.point)!=1:return None
   k=w.index(self.point)
   if not 0<k<len(w)-1:return None
   w=w[:k]+w[k+1:]
  if not w or any(x not in self.D for x in w):return None
  return Num(tuple(w),k,bool(n))
 def question(self,w):
  V=[];i=0;D=set(self.D)
  while i<len(w):
   if w[i]not in D:i+=1;continue
   a=i;j=i+1
   while j<len(w)and w[j]in D:j+=1
   if self.point is not None and j+1<len(w)and w[j]==self.point and w[j+1]in D:
    j+=2
    while j<len(w)and w[j]in D:j+=1
   if self.sign is not None and a>0 and w[a-1]==self.sign and (self.attach_mode or a<2 or w[a-2]not in D):a-=1
   v=self.parse_num(w[a:j]);assert v is not None;V.append((a,j,v));i=j
  if len(V)!=2 or V[0][1]>V[1][0]:return None
  # Tuple literal gaps avoids any sentinel collision, template learns
  # arbitrary wording and operand order. No op semantics supplied.
  (a,b,x),(c,d,y)=V;return(w[:a],w[b:c],w[d:]),x,y

def records(raw):
 p=0
 for z in raw.split(b'\n\n'):
  if not z:p+=2;continue
  q,a=z.split(b'\n');yield p+len(q)+1,q,a;p+=len(z)+2

def discover(R):
 W=[a for i,q,a in R];A=set(x for a in W for x in a);signs=[None]+[x for x in sorted(A)if all(x not in a[1:]for a in W)];points=[None]+[x for x in sorted(A)if all(a.count(x)<=1 and (x not in a or a[0]!=x and a[-1]!=x)for a in W)];Q=[]
 for s in signs:
  for p in points:
   if s is not None and p==s:continue
   D=tuple(sorted(A-{s,p}));
   if len(D)<2:continue
   for mode in (0,1)if s is not None else(0,):
    G=Grammar(D,s,p,mode);T=defaultdict(list);badA=badQ=0
    for i,q,a in R:
     z=G.parse_num(a)
     if z is None:badA+=1;continue
     v=G.question(q)
     if v is None:badQ+=1;continue
     t,x,y=v;T[t].append((i,x,y,z))
    Q.append((G,T,dict(grammar=G.wire().hex(),digits=len(D),sign=s,point=p,attach_mode=mode,valid_answers=len(R)-badA,contexts=len(R)-badA-badQ,templates=len(T),largest=max(map(len,T.values()),default=0))))
 Q.sort(key=lambda x:(-x[2]['contexts'],-x[2]['valid_answers'],x[2]['templates'],len(x[0].wire()),x[0].wire()));return Q
if __name__=='__main__':
 t=perf_counter();raw=Path('dm_math_phase69_fit.raw').read_bytes();R=list(records(raw));Q=discover(R);J=dict(scope='raw source numeral syntax candidates, no decoded values or operation labels',records=len(R),candidates=[r for G,T,r in Q],seconds=perf_counter()-t);Path('dm_math_phase69_schema_result.json').write_text(json.dumps(J,indent=2));print(J)
