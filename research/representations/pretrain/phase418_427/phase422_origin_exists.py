"""Exact causal existential event under actual independently drawn
prior-origin tickets: at least one occurrence in the completed field
has ultimate root in an earlier field iff at least one of that field's
occurrences chose a direct parent in an earlier field. Product of no
cross-parent probabilities, no semantic feature. TRAIN only.
"""
from pathlib import Path
from phase416_raw_gate_reader import Online
from recovered_source_base import dy
from fractions import Fraction as F
import struct,json,pickle,time,resource
def main():
 t=time.monotonic();M=Online.read(Path('phase416_raw_gate_portable.private.bin').read_bytes());z=Path('phase411_raw_event_tape.private.bin').read_bytes();K,T=struct.unpack_from('<QQ',z,4);assert z[:4]==b'RQT1'and len(z)==20+37*T
 bits=24+T.bit_length();S=1<<bits;D=M.gate.d;H=M.P.M.h
 def floor(q):return q.numerator//q.denominator
 def ceil(q):return -((-q.numerator)//q.denominator)
 frames=[];field=[];B={};hist=[];noL=noU=S;total=[[0,0]for _ in H];nonzero=[0]*K;positive=0
 for e in range(T):
  y,j,flags=struct.unpack_from('<HHB',z,20+37*e)
  if flags&1:B={};hist=[];field=[]
  keys=tuple(tuple(hist[len(hist)-k:])for k in range(0,min(D,len(hist))+1));k=next((x for x in reversed(keys)if x in B),None);row=B.get(k);r=M.gate.rate(j,b''.join(q.to_bytes(2,'little')for q in k))if row else F(0)
  if r:
   n,C=row;v=C.get(y)
   if v and sum(v[:j]):
    h=sum(v);earlier=sum(v[:j]);assert h>=earlier>0
    if y==256:invL=invU=1/H[j]
    else:
     a,b,c,d=struct.unpack_from('<QQqq',z,20+37*e+5);invL=dy(a,c)/(1-H[j]);invU=dy(b,d)/(1-H[j])
    A,B0=r.numerator,r.denominator;R=B0*(n+1)-A*n
    pL=earlier*A*invL/(R+A*h*invL);pU=earlier*A*invU/(R+A*h*invU)
    assert 0<pL<=pU<1
    noL=floor(noL*(1-pU));noU=ceil(noU*(1-pL));positive+=1
  for k in keys:
   n,C=B.get(k,(0,{}));v=C.setdefault(y,[0]*K);v[j]+=1;B[k]=(n+1,C)
  if D:hist.append(y);hist=hist[-D:]
  if y==256:
   l,u=S-noU,S-noL;assert 0<=l<=u<=S;field.append((l,u));total[j][0]+=l;total[j][1]+=u;nonzero[j]+=l>0;noL=noU=S
   if flags&4:assert len(field)==K;frames.append(tuple(field))
 Path('phase422_origin_exists.private.bin').write_bytes(pickle.dumps((bits,frames),protocol=5));R=dict(scope='actual JLG1 source complete existential cross-field ancestry event; no observed target used in preceding-field event; independent posterior choices on fixed observed raw prefix; not reasoning',events=T,frames=len(frames),cross_parent_events=positive,phase_nonzero=nonzero,phase_expected_existential=[[v/S for v in row]for row in total],fixed_point_bits=bits,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase422_origin_exists.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
