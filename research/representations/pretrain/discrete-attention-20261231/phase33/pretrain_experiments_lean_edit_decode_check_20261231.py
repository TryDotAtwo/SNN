"""Exact independent source suffix and full streaming replay controls; FIT only."""
from pathlib import Path
from fractions import Fraction as F
import json,random,time,collections,math
import numpy as np
import lean_decode as D
import lean_source_abi as S
import source_gate as G
import edit_fit as E
R=Path(__file__).resolve().parent
rng=random.Random(212345)
def brute(x,p):
 x=x+b'\xfe'
 for k in range(min(len(x),len(p)),-1,-1):
  w=p[-k:] if k else b''
  c=collections.Counter(x[i+k]for i in range(len(x)-k)if x[i:i+k]==w)
  if c:return (k,sum(c.values()),len(c),max(c.values())),dict(c)
 raise AssertionError()
n=0
for _ in range(100):
 x=bytes(rng.randrange(5)+65 for _ in range(rng.randrange(40)))
 y=bytes(rng.randrange(6)+65 for _ in range(40));S0=S.Source(x);p=b''
 for b in y:
  assert S0.info()==brute(x,p);S0.observe(b);p+=bytes([b]);n+=1
def check_small():
 cnt=0
 for name in ('retrieval','gated_source','mono','jump','mix_mono','mix_jump'):
  cp=(R/(name+'.bin')).read_bytes();d=D.Decoder(cp)
  for _ in range(4):
   d.reset();x=bytes(rng.randrange(4)+65 for _ in range(rng.randrange(10)))
   for b in x+b'\xff':assert d.prob(b)==d.observe(b)
   # Deliberately choose mismatch/short/marker paths, no corpus.
   y=bytes(rng.randrange(5)+65 for j in range(6))+b'\xfe'
   for b in y:
    v=d.vector();assert sum(v)==1 and min(v)>0;assert v[b]==d.prob(b)==d.observe(b);cnt+=256
   assert d.phase==2
 return cnt
def fit_replay(name):
 cp=(R/(name+'.bin')).read_bytes();base,w=D.unpack(cp);data=E.Data(base);tree,beta,lit=S.readwire(w);f=G.Fit(data,w);batch=f.score(tree,beta)
 dec=D.Decoder(cp);g=F(beta,256);rows=0;bits=0.;st=time.perf_counter()
 # Conditional source law full-path comparison by exact selected Fractions.
 # Batch uses grouped whole-event likelihood, streaming posterior updates one token.
 score=E.copy_score(data.rawscore)
 for i,(raw,m) in enumerate(zip(data.D,data.slen)):
  m=int(m);dec.reset();n=F(1);b=F(1)
  for t,y in enumerate(raw):
   p=dec.observe(y);q=F(int(data.bn[int(data.off[i])+t]),1<<64)
   if t<=m:assert p==q
   else:n*=p;b*=q
  r=n/b;E.factor(score,r);rows+=1
 assert score.S==batch['raw'].S and score.Z==batch['raw'].Z
 return dict(name=name,docs=rows,raw_bits=score.bits(),sha=E.sha(cp),sec=time.perf_counter()-st)
print(json.dumps(dict(brute_source_states=n,all_byte_cells=check_small(),replay=fit_replay(__import__('sys').argv[1]))),flush=True)

