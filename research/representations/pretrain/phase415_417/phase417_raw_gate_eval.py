"""Prospective frozen raw model validation on NEW raw ordered frames.
Shared trained PPM/direct word state reset EACH frame, causal within-frame
updates; same-code whole-frame vs per-field local memory reset, and old
no-gate baseline. Full raw NLL, no answer correctness/semantic feature.
"""
from pathlib import Path
from phase416_raw_gate_reader import Online,KReader
from directed_source_score import ticks
from fractions import Fraction as F
from collections import Counter
import base64,json,time,sys,resource,hashlib

class Cache:
 def __init__(self,D):self.D=D;self.C={};self.h=[]
 def factor(self,j,y,p,G):
  z=len(self.h);keys=tuple(b''.join(a.to_bytes(2,'little')for a in self.h[z-k:])for k in range(0,min(z,self.D)+1));key=next((k for k in reversed(keys)if k in self.C),None);C=self.C.get(key,Counter());n=sum(C.values());r=G.rate(j,key)if n else F(0);v=1-r+r*(1+F(C[y],1)/p)/(n+1)
  for k in keys:self.C.setdefault(k,Counter())[y]+=1
  if self.D:self.h.append(y);self.h=self.h[-self.D:]
  return v

def clone(P):
 Q=KReader(P.M);Q.C={k:Counter(v)for k,v in P.C.items()};Q.used=P.used;Q.last=P.last;Q.fields=P.fields;Q.offset=P.offset;Q.dropped=P.dropped;assert Q.reset_boundary();return Q

def main(spec,cp,data,out):
 t=time.monotonic();D=json.loads(Path(spec).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(cp)==D['frozen_model_sha256']and sha(__file__)==D['evaluator_sha256'];assert all(sha(p)==h for p,h in D['dependencies_sha256'].items());M=Online.read(Path(cp).read_bytes());assert all(not M.A[j]for j,k in M.gate.over)and all(not M.A[j]or not r for j,r in M.gate.default.items());I=tuple(tuple(base64.b64decode(y,validate=True)for y in r['fields'])for r in map(json.loads,Path(data).read_text().splitlines()));K=len(M.P.M.h);assert all(len(f)==K for f in I);S=1<<24;N=[[0,0]for _ in range(K)];gain=[[0,0]for _ in range(K)];ab=[[0,0]for _ in range(K)];counts=Counter();symbols=0;raw=0;done=0
 for i,f in enumerate(I,1):
  if time.monotonic()-t>D['wall_limit_seconds']:break
  P=clone(M.P);C=Cache(M.gate.d);pair=[0,0];pair_ab=[0,0]
  for j,w in enumerate(f):
   L=Cache(M.gate.d);p0=F(1);l=h=0;pl=ph=0
   for y in (*w,256):
    p=P.observe(y);p0*=p;a,b=ticks(C.factor(j,y,p,M.gate),24);l+=a;h+=b;a,b=ticks(L.factor(j,y,p,M.gate),24);pl+=a;ph+=b;symbols+=1
   if M.A[j]:
    assert l==h==pl==ph==0;C0=M.C[j];p0=(p0+C0[w])/(sum(C0.values())+1)
   a,b=ticks(p0,24);N[j][0]-=b;N[j][1]-=a;gain[j][0]+=l;gain[j][1]+=h;ab[j][0]+=pl;ab[j][1]+=ph;pair[0]+=l;pair[1]+=h;pair_ab[0]+=pl;pair_ab[1]+=ph;raw+=len(w)
  counts['gate_better_base']+=pair[0]>0;counts['base_better_gate']+=pair[1]<0;counts['gate_base_equal_or_unresolved']+=pair[0]<=0<=pair[1];counts['frame_cache_better_field_cache']+=pair[0]>pair_ab[1];counts['field_cache_better_frame_cache']+=pair[1]<pair_ab[0];counts['frame_field_equal_or_unresolved']+=not(pair[0]>pair_ab[1]or pair[1]<pair_ab[0]);done=i
  if i%50==0:print('complete fresh raw frames',i,'of',len(I),'seconds',round(time.monotonic()-t,2),flush=True)
 def report(n,g,a):return dict(base_NLL=[x/S for x in n],learned_raw_gain=[x/S for x in g],learned_NLL=[(n[0]-g[1])/S,(n[1]-g[0])/S],field_reset_raw_gain=[x/S for x in a],learned_vs_field_reset=[(g[0]-a[1])/S,(g[1]-a[0])/S])
 total=report([sum(x[i]for x in N)for i in(0,1)],[sum(x[i]for x in gain)for i in(0,1)],[sum(x[i]for x in ab)for i in(0,1)]);fee=8*len(M.gcp);total['paid_gain_after_entire_gate_code']=[x-fee for x in total['learned_raw_gain']]
 R=dict(scope='fresh frozen independent raw ordered field input+observed response NLL only; exact same full trained state per frame, same direct raw donor, learned frame-local gates vs same gate field-reset ablation. No answer correctness or GPU claim',frames=done,expected=len(I),complete=done==len(I),symbols=symbols,raw_bytes=raw,gate_code_bytes=len(M.gcp),phases=[report(n,g,a)for n,g,a in zip(N,gain,ab)],whole=total,paired_sign=dict(counts),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out).write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(*sys.argv[1:])
