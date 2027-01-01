"""Causal origin law induced by actual JLG1 weights, all observed TRAIN
events. Old/reserve branch births a fresh anchor; local branch chooses
uniformly from the actual matching prior occurrences of its selected
cache row. No semantic names, response targets, new tests, or extra
learned operation. Directed intervals for ultimate root phase.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from phase416_raw_gate_reader import Online
from recovered_source_base import dy
import struct,sys,time,json,pickle,resource

def main():
 t=time.monotonic();M=Online.read(Path('phase416_raw_gate_portable.private.bin').read_bytes());z=Path('phase411_raw_event_tape.private.bin').read_bytes();K,T=struct.unpack_from('<QQ',z,4);assert z[:4]==b'RQT1'and len(z)==20+37*T
 # At most T causal additions/roundings in one ancestor chain; 24-bit
 # score resolution plus bit_length(T) ensures per-chain absolute fixed
 # point rounding allowance <= 2^-24 (separate from input intervals).
 bits=24+T.bit_length();S=1<<bits
 def floor(x):return x.numerator//x.denominator
 def ceil(x):return -((-x.numerator)//x.denominator)
 D=M.gate.d;H=M.P.M.h;bank={};history=[];frames=[];field=[];accL=[0]*K;accU=[0]*K;cnt=0;active=hit=0;copy=[0,0];phaseCopy=[[0,0]for _ in H];events=[0]*K;peak=0;live=0
 for e in range(T):
  y,j,flags=struct.unpack_from('<HHB',z,20+37*e)
  if flags&1:bank={};history=[];field=[];live=0
  keys=tuple(tuple(history[len(history)-k:])for k in range(0,min(D,len(history))+1))
  k=next((x for x in reversed(keys)if x in bank),None)
  row=bank.get(k);r=M.gate.rate(j,b''.join(q.to_bytes(2,'little')for q in k))if row is not None else F(0)
  L=[0]*K;U=[0]*K;L[j]=U[j]=S
  if r:
   active+=1;n,C=row;v=C.get(y)
   if v is not None:
    hit+=1;h,lo0,hi0=v
    if y==256:invL=invU=1/H[j]
    else:
     a,b,c,d=struct.unpack_from('<QQqq',z,20+37*e+5);invL=dy(a,c)/(1-H[j]);invU=dy(b,d)/(1-H[j])
    A=r.numerator;B=r.denominator;R=B*(n+1)-A*n;assert R>0 and h>0
    pL=A*invL/(R+A*h*invL);pU=A*invU/(R+A*h*invU)
    # Every matching prior physical occurrence has equal posterior
    # parent probability. Root distribution is linear in the parent
    # marginals because each choice's parent is strictly earlier.
    for m in range(K):
     if m==j:
      # Algebraically cancel self-root mass from old/reserve term.
      # root_j = 1 - parent_weight * sum_i(1 - root_i[j])
      L[m]=max(0,S-ceil(pU*(h*S-lo0[m])));U[m]=min(S,S-floor(pL*(h*S-hi0[m])))
     else:L[m]=max(0,floor(pL*lo0[m]));U[m]=min(S,ceil(pU*hi0[m]))
    assert all(0<=a<=b<=S for a,b in zip(L,U)) and sum(L)<=S<=sum(U)
    copy[0]+=floor(pL*h*S);copy[1]+=ceil(pU*h*S)
   # prior y miss => root in current phase exactly, independent of gate
  events[j]+=1;phaseCopy[j][0]+=sum(L[:j]);phaseCopy[j][1]+=sum(U[:j])
  for m in range(K):accL[m]+=L[m];accU[m]+=U[m]
  cnt+=1
  for k in keys:
   n,C=bank.get(k,(0,{}));v=C.get(y)
   if v is None:C[y]=[1,L.copy(),U.copy()];live+=1
   else:
    v[0]+=1
    for m in range(K):v[1][m]+=L[m];v[2][m]+=U[m]
   bank[k]=(n+1,C)
  peak=max(peak,live)
  if D:history.append(y);history=history[-D:]
  if y==256:
   assert sum(accL)<=cnt*S<=sum(accU)
   field.append((cnt,tuple(accL),tuple(accU)));accL=[0]*K;accU=[0]*K;cnt=0
   if flags&4:assert len(field)==K;frames.append(tuple(field))
 assert len(frames)*K==sum(1 for i in frames for _ in i)
 # source-only aggregate and latent field state for next physical head,
 # never serialize raw provenance occurrence or target content publicly.
 Path('phase419_raw_origin_fields.private.bin').write_bytes(pickle.dumps((bits,frames),protocol=5))
 R=dict(scope='actual JLG1 posterior origin attribution on all TRAIN raw source events; no response target used in attribution, earlier field is causal. Ultimate root phase and uniform event origin posterior; intervals only, no reasoning claim',events=T,frames=len(frames),gate_active=active,gate_hit=hit,posterior_expected_parent_draws=[v/S for v in copy],phase_events=events,expected_root_in_earlier_phase=[[v/S for v in row]for row in phaseCopy],peak_count_records=peak,fixed_point_bits=bits,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase419_raw_provenance.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
