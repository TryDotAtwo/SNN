"""Portable raw composition model from source-learned finite syntax.
Consensus is conservative over the retained exact version space; single
candidate is the compact source-MDL control, no held-out selection.
"""
from dm_math_phase70_syntax import *
from dm_math_phase69_schema import Grammar
from dm_math_phase69_model import direct_lex,key,contexts
from raw_semantic_launch_world import wire as ns_wire
from learned_joint_encoding import permwire,punrank
from functools import cached_property

def pairkey(a,b):return field(a)+field(b)
def unpair(z):a,p=readfield(z,0);b,p=readfield(z,p);assert p==len(z);return a,b

def commonwire(M):
 C=len(M.G.D);d=b'\x01'+permwire(M.digit_map)if M.radix==C else b'\x00'+b''.join(put(v)for v in M.digit_map)
 return field(M.G.wire())+put(M.radix)+field(d)+bytes([M.reverse])
def commonread(z):
 g,p=readfield(z,0);G=Grammar.read(g);rad,p=get(z,p);d,p=readfield(z,p);rev=bool(z[p]);assert p+1==len(z);C=len(G.D);D=[];k=1
 if d[0]==1:
  assert rad==C
  if d[k]==1:x,k=get(d,k+1);D=punrank(C,x)
  else:
   assert d[k]==0;k+=1
   for _ in range(C):v,k=get(d,k);D.append(v)
 else:
  assert d[0]==0
  for _ in range(C):v,k=get(d,k);D.append(v)
 assert k==len(d) and rad>=2 and len(D)==C and len(set(D))==C and all(0<=x<rad for x in D);M=Model(b'',G,rad,tuple(D),rev,(),b'',(1,1));assert commonwire(M)==z;return M

def syntaxwire(s):
 A,Z,bs,r,a,ids=s;return bytes([A,Z])+field(bytes(bs))+field(bytes(r))+field(bytes(a))+b''.join(put(v)for v in ids)
def syntaxread(z):
 A,Z=z[:2];bs,p=readfield(z,2);r,p=readfield(z,p);a,p=readfield(z,p);ids=[]
 for _ in bs:v,p=get(z,p);ids.append(v)
 assert p==len(z) and A!=Z and len(bs)>0 and tuple(bs)==tuple(sorted(set(bs))) and A not in bs and Z not in bs and len(r)==len(bs) and set(r)==set(range(max(r)+1)) and len(a)==max(r)+1 and all(x in (0,1)for x in a);s=A,Z,tuple(bs),tuple(r),tuple(a),tuple(ids);assert syntaxwire(s)==z;return s

def dictwire(D):
 K=tuple(sorted(D));return field(bankwire(K))+b''.join(put(D[k])for k in K)
def dictread(z):
 b,p=readfield(z,0);A=bankread(b);D={}
 for k in A:v,p=get(z,p);D[k]=v
 assert p==len(z);return D

@dataclass
class Composition:
 base:bytes
 numeric:Model
 sep:bytes|None
 symbols:tuple
 op_codes:tuple
 wrappers:tuple
 direct:dict
 syntaxes:tuple
 gate:tuple
 def wire(self):
  assert self.op_codes==tuple(sorted(set(self.op_codes)))and self.wrappers==tuple(sorted(set(self.wrappers)))and self.syntaxes==tuple(sorted(set(self.syntaxes)))and len(self.syntaxes)>0 and all(a>0 for a in self.gate)
  assert self.symbols==tuple(sorted(set(self.symbols))) and all(0<=i<len(self.op_codes)for i in self.direct.values()) and (self.sep is None or len(self.sep)==1 and self.sep[0] not in self.numeric.G.D and self.sep[0] not in (self.numeric.G.sign,self.numeric.G.point))
  for A,Z,bs,r,a,ids in map(syntaxread,self.syntaxes):
   assert A!=self.numeric.G.sign and Z!=self.numeric.G.sign and set(bs)|{A,Z}==set(self.symbols) and all(0<=i<len(self.op_codes)for i in ids)
  return b'DMC1'+field(self.base)+field(commonwire(self.numeric))+field(self.sep or b'')+field(bytes(self.symbols))+field(bankwire(self.op_codes))+field(bankwire(self.wrappers))+field(dictwire(self.direct))+field(bankwire(self.syntaxes))+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'DMC1';p=4;B,p=readfield(z,p);n,p=readfield(z,p);s,p=readfield(z,p);l,p=readfield(z,p);o,p=readfield(z,p);w,p=readfield(z,p);d,p=readfield(z,p);c,p=readfield(z,p);a,p=get(z,p);b,p=get(z,p);M=cls(B,commonread(n),s or None,tuple(l),bankread(o),bankread(w),dictread(d),bankread(c),(a,b));assert p==len(z)and M.wire()==z;return M
 @cached_property
 def op(self):return tuple(map(decodeop,self.op_codes))
 @cached_property
 def spec(self):return tuple(map(syntaxread,self.syntaxes))
 @cached_property
 def lex(self):return Lex(self.symbols,self.numeric.G.sign)
 def predict_value(self,q):
  M=self.numeric;p=M.G.question(q)
  if p is not None:
   k,x,y=p;k=key(k)
   if k in self.direct:return self.op[self.direct[k]].predict(M.val(x),M.val(y))
  r=self.lex.split(M,q)
  if r is None:return None
  w,T=r
  if pairkey(*w)not in self.wrappers:return None
  value=None;first=True
  # Share parse trees across version space; all retained grammars must agree.
  cache={}
  for A,Z,bs,rank,assoc,ids in self.spec:
   tr=parse(T,A,Z,M.G.sign,bs,rank,assoc)
   if tr is None:return None
   k=(tr,bs,ids)
   if k not in cache:cache[k]=evaluate(tr,dict(zip(bs,(self.op[i]for i in ids))))
   v=cache[k]
   if v is None or (not first and v!=value):return None
   value=v;first=False
  return value
 def predict(self,q):return arender(self.numeric,self.predict_value(q),self.sep)
 def table(self,raw):
  R=[];known=matched=0;maxword=0
  for i,q in contexts(raw):
   if i>=len(raw):continue
   w=self.predict(q)
   if w is None:continue
   a=w+b'\n\n';k=min(len(a),len(raw)-i);T=Counter();known+=1;maxword=max(maxword,len(a))
   if k and raw[i:i+k]==a[:k]:T[k,int(k<len(a))]=F(1);matched+=1
   R.append((i,T))
  return ns_wire(R),dict(active=known,matched=matched,max_word=maxword)

def build():
 t=perf_counter();P=Model.read(Path('dm_math_phase69_selected.bin').read_bytes());J=json.load(open('dm_math_phase70_syntax_result.json'));K=json.load(open('dm_math_phase70_rational_source.json'));assert J['complete'] and J['survivors'];O=tuple(bytes.fromhex(s)for s in J['operator_code']);X=tuple(sorted(syntaxwire(s)for s in J['survivors']));D={key(tuple(bytes.fromhex(w)for w in d['template'])):O.index(bytes.fromhex(d['wire']))for d in K['direct']};W=tuple(sorted(pairkey(*(bytes.fromhex(x)for x in w))for w,n in J['wrappers']));S=tuple(sorted(map(int,K['operator_symbols'])));sep=bytes.fromhex(K['separator']);
 allm=Composition(b'',P,sep,S,O,W,D,X,(1,1));choices=[]
 for v in X:
  m=Composition(b'',P,sep,S,O,W,D,(v,),(1,1));choices.append((len(m.wire()),m.wire()))
 # No chosen external syntax, tie by canonical physical code.
 single=Composition.read(min(choices)[1]);allm=Composition.read(allm.wire());raw=Path('dm_math_phase70_fit.raw').read_bytes();out={}
 for k,m in [('single',single),('consensus',allm)]:
  u=perf_counter();z=m.wire();ns,a=m.table(raw);assert a['matched']==a['active']==J['records'];Path('dm_math_phase70_'+k+'.head').write_bytes(z);Path('dm_math_phase70_'+k+'.nsl').write_bytes(ns);out[k]=dict(a,bytes=len(z),seconds=perf_counter()-u)
 assert Path('dm_math_phase70_single.nsl').read_bytes()==Path('dm_math_phase70_consensus.nsl').read_bytes();out['total_seconds']=perf_counter()-t;out['strict_bracket_close']=True;Path('dm_math_phase70_model_fit.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':build()

def prune_unused(M):
 # Exact semantics-preserving program slicing, not a data-dependent heuristic.
 used=set(M.direct.values())|{i for A,Z,bs,r,a,ids in M.spec for i in ids};old=sorted(used);I={v:i for i,v in enumerate(old)};O=tuple(M.op_codes[i]for i in old)
 S=tuple(sorted(syntaxwire((A,Z,bs,r,a,tuple(I[i]for i in ids)))for A,Z,bs,r,a,ids in M.spec));D={k:I[i]for k,i in M.direct.items()};N=Composition(M.base,M.numeric,M.sep,M.symbols,O,M.wrappers,D,S,M.gate);assert Composition.read(N.wire()).wire()==N.wire();return N
