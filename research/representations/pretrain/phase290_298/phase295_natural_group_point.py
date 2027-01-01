"""Exact actual complete directed source point for persistent expert groups.
Symmetric finite prior over neutral old plus physical rate proposals,
actual previous observed evidence state only. No train-state code claim.
"""
import json,sys,time,resource
from pathlib import Path
from fractions import Fraction as F
from math import ceil
from phase294_natural_evidence_preflight import setup
from phase194_joint_local import read_jml
from causal_evidence_training import Machine,_pair,tag
from prequential_group_evidence import Row,Exp2,logpair
from predictive_state_operations import ticks
from latent_rule_provenance import Arena
def run(sec,records):
 d=setup(sec,records);t=d['t'];base=d['base'];rli=d['rli'];lengths=d['lengths'];L=d['L'];W=d['W'];bits=d['bits'];Z=d['Z'];_,r,_=read_jml(base);g=F(*r)
 P=json.loads(Path('phase294_natural_evidence_preflight.json').read_text());assert P['tag_certified'] and P['threshold'] is None and P['events']==sum(n+1 for n in lengths) and P['old_rate']==str(g)
 R=next(r for r in P['conditional_groups']if r['reset'] and not r['phase'] and r['uses_evidence'])
 # Smallest physical ULEB plateau proposal for each actual best group,
 # counts themselves based on source size/curvature rather than guessed prior.
 A={g}
 for r in R['group_rows']:
  x=F(r['alpha_upper_proposal']);n=ceil(127*x);m=max(1,ceil(127*(1-x)));A.add(F(n,n+m))
 rates=(g,*sorted(A-{g}));tickets=(1,)*len(rates);M=Machine.previous(None,True,False);N=sum(n+1 for n in lengths);D={};C=Row(len(rates));s=M.initial;i=0
 H=Arena(L)
 try:
  for n in lengths:
   for j in range(n+1):
    a,b=_pair(rli,i,L);q=tag(a,b,None);assert q is not None;L.charge(1);W.charge(len(rates),kind='actual directed finite rate bank source')
    v=[(0,0)]
    for x in rates[1:]:
     z=((1-x+x*a)/(1-g+g*a),(1-x+x*b)/(1-g+g*b));v.append(logpair((min(z),max(z)),bits))
    k=M.context(s,0)
    if k not in D:H.add(2+4*len(rates));D[k]=Row(len(rates))
    D[k].add(tuple(v));C.add(tuple(v));s=M.advance(s,q,j==n);i+=1
  assert i==N
  E=Exp2(bits,tickets,L);rows=[];raw=[0,0];point=[0,0]
  for k,p in D.items():
   logs=p.logs();lo,hi=E.score(logs)
   raw[0]+=lo;raw[1]+=hi
   b=max(range(len(logs)),key=lambda j:logs[j][0]);point[0]+=logs[b][0];point[1]+=logs[b][1];rows.append(dict(group=k,events=p.n,mixture_gain_bits=[lo/Z,hi/Z],best_fixed_rate=str(rates[b]),best_fixed_gain_bits=[x/Z for x in logs[b]]))
  c=E.score(C.logs())
  return dict(scope='actual complete natural TRAIN held-in two-part candidate evidence, causal prior-comparison state reset observed STOP, symmetric shared finite rate bank; raw directed source gain only before portable model physical fee and exact reader replay',events=N,fields=len(lengths),old_rate=str(g),rates=[str(x)for x in rates],tickets=tickets,machine_bytes=len(M.wire()),groups=rows,persistent_group_raw_bits=[x/Z for x in raw],context_free_same_bank_raw_bits=[x/Z for x in c],best_fixed_group_raw_bits=[x/Z for x in point],seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 finally:H.close()
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase295_natural_group_point.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
