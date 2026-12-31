"""Constructed source-only KRL1 count/list acquisition + exact online parity."""
from fractions import Fraction as F
from math import prod
from causal_keyed_writer import Source as KSource,Schema,Model as KModel
from phase88_frozen_context import wire
from reward_transducer_search import Meter
from relational_raw_program import *
base=wire({})
W=(Schema((b'w',None,None),(1,),(2,)),)
C=Schema((b'c',None),(1,))
L=Schema((b'l',None),(1,))
# Arbitrary opaque count words and learned list affixes, no numeric
# spelling convention. A separate actual strict final censor.
docs=[]
for j in range(3):
 a,b=(b'alpha',b'beta')if j%2 else(b'kira',b'mira')
 d=b'w '+a+b' s\nw '+b+b' s\n'
 d+=(b'c s\topaqueplural\n')*3
 d+=(b'l s\t<'+a+b'::'+b+b'>\n')*3
 d+=b'w '+a+b' t\n'
 d+=(b'c s\topaquesingle\n')*3
 docs.append(d)
docs.append(b'w q s\nc s\topaq')
raw=b''.join(docs);off=[0]
for d in docs:off.append(off[-1]+len(d))
S=KSource(raw,off,base,Meter(10**8,10**7,20));L0=Ledger(S)
hc=Shape(C,W,(1,),(0,));hl=Shape(L,W,(1,),(0,))
h0=Shape(C,(),(),());R=L0.compile((hc,hl,h0))
assert all(U==()for q,U in R[h0]) and len(R[h0])==19
assert len(R[hc])==19 and len(R[hl])==9
count=Count(((1,b'opaquesingle\n'),(2,b'opaqueplural\n')))
listing=List(0,b'<',b'',b'::',b'>')
assert all(m for q,m in effects(S,R[hc],count)) and all(m for q,m in effects(S,R[hl],listing))
assert count in count_menu(Fit(S,Model(base),L0),hc,R[hc])[0]
assert listing in set(list_candidates(S,R[hl]))
F0=Fit(S,Model(base),L0);P,A=propose(F0,hc,R[hc],include_lists=False)
assert P is not None and isinstance(P[1],Count)
assert F0.accept(hc,P[1],R[hc],P[2]) is not None
P,A=propose(F0,hl,R[hl],include_lists=True)
assert P is not None and isinstance(P[1],List)
assert F0.accept(hl,P[1],R[hl],P[2]) is not None
M=Model.read(F0.M.wire());N,Z=old_scores(S,M,L0);assert N==F0.N and Z==F0.Z
# Exact actual online raw probability / shared uniform base
online=Online(M);r=F(1)
for d in docs:
 online.reset()
 for y in d:r*=256*online.observe(y)
assert r==prod(n/z for n,z in zip(N,Z))
# Fee lower safe all actual offered renderer classes incl shared code.
for h in (hc,hl):
 for T in (count,listing,One(),Count(((0,b'X\n'),))):
  q=F0.fee(h,T,F(2,3))
  if q is not None:assert fee_lower(F0,h)<=q
# Matched zero-writer control has a proper native arm and lower
# code than arbitrary memory definitions; exact source score parity.
M0=Model(base,(Program(h0,Count(((0,b'opaqueplural\n'),)),F(2,3)),))
M0=Model.read(M0.wire());N0,Z0=old_scores(S,M0,L0);P0=Online(M0);r=F(1)
for d in docs:
 P0.reset()
 for y in d:r*=256*P0.observe(y)
assert r==prod(n/z for n,z in zip(N0,Z0))
assert tuple(reader_schemas((b'a b c'.split(),),2))
assert tuple(writer_schemas((b'a b c'.split(),),2,1))
print('PASS KRL1',len(raw),'constructed bytes',len(S.Q),'onsets',len(M.wire()),'B',F0.accepted)

