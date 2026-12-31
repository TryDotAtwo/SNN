"""Portable RS1 loader; prior two native operators installed from earlier raw fit, WB included."""
from record_fold_deploy import unpack
from raw_latent_scope import Kernel
def load(payload):
 if len(payload)<9:raise ValueError('short RS1')
 n=int.from_bytes(payload[:2],'big');wire=payload[2:2+n];bg,extra=unpack(payload[2+n:])
 if extra is not None or wire[:3]!=b'RS1' or len(wire)<8:raise ValueError('RS1')
 scope=wire[3];tick=wire[4];p=5;ops=[]
 if scope>3 or tick not in (1,2,3):raise ValueError('scope')
 for _ in range(2):
  if p>=n:raise ValueError('truncated')
  m=wire[p];p+=1;x=wire[p:p+m];p+=m
  if len(x)!=m or m<13 or x[0]!=1:raise ValueError('bad operation frame')
  from raw_mixture_grammar import unpackprogram
  (o,i,a,ki,v,(left,right,rev,acc)),g,pol=unpackprogram(x)
  if o==i or not 1<=len(ki)<a or len(set(ki+(v,)))!=len(ki)+1 or max(ki+(v,))>=a or rev>1 or acc>=len(ki) or max(g)>3 or pol>3:raise ValueError('operation')
  ops.append(x)
 if p!=n:raise ValueError('extra data')
 return bg,ops,('global','iid','operand','accumulator')[scope],tick
