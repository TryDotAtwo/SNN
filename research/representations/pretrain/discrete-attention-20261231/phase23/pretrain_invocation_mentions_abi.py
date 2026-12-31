"""Optional deployed-wire ABI smoke on fabricated prefixes only; read exactly six public research checkpoints,
never a training or validation input. Run from prior root invocation workspace with its Python modules."""
import os,hashlib
from invocation_deploy import Invocation
from invocation_shape2_deploy import Model
from mention_index import Mentions
from mention_pointer import atom
def check():
 out=[]
 for name in ('invocation_literal.bin','invocation_adjacent.bin','invocation_copy_chronological.bin','invocation_copy_reverse.bin','invocation_shape2_1.bin','invocation_shape2_2.bin'):
  wire=open(name,'rb').read()
  if not wire:
   out.append(dict(wire=name,sha=hashlib.sha256(wire).hexdigest(),off=True,fabricated_prefix_scores=0));continue
  m=(Model if wire[:4]==b'IVK2' else Invocation)(wire);checks=0;positive=0;nonunit=0
  for head in (b'01.0 next 7, then 01.0 ',b'4.3.2 next 2 and 4.3 '):
   p=head+m.trigger;raw=bytearray();I=Mentions(raw,9,255)
   for y in p:raw.append(y);I.observe(y)
   cp=I.cut();x=m.source(p);y=atom(m,I,cp);assert bool(x)==bool(y)
   if x is None:continue
   probes=(b'',b'!!!',b'0',b'01',b'01.0',b'01.0+',b'2',b'4',b'7',b'7,',b'4.3')
   if getattr(m,'literal',False):probes+=tuple(m.constant[:i] for i in range(len(m.constant)+1))
   for v in probes:
    a=x(v);b=y(v);assert a==b,(name,v,a,b);checks+=1;positive+=a>0;nonunit+=0<a<1
  out.append(dict(wire=name,sha=hashlib.sha256(wire).hexdigest(),fabricated_prefix_scores=checks,positive=positive,strictly_fractional=nonunit))
 return out
