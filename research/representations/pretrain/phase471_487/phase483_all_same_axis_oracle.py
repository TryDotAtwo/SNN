"""Rigorous arbitrary adaptive SAME-axis query-neutral coupling oracle.
Fixed prequery prior conditional within endpoint cut group. For every
actual observed query event, all donor/source couplings preserve the
original QFC donor marginal. Target-aware coupling can maximally move
hit mass to highest target-conditional groups, an optimistic relaxation
never a deployable or shared learned law. No enumeration of permutations.
"""
from pathlib import Path
from fractions import Fraction as F
from bisect import bisect_left
from causal_native_package import Reader
from directed_source_score import fit_rate,score
import pickle,json,time,resource
def main():
 t=time.monotonic();P=pickle.loads(Path('phase476_prequery_marginals.private.bin').read_bytes());r=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert r.raw(4)==b'QFC1';lam=F(r.uint(),r.uint());S=1<<44;O=[]
 for side in (0,1):
  W=[];mean=0.;maxg=0.;C=0
  for r in P:
   pos=r['positions'];N=len(pos);lo=[0]*(N+1);hi=lo.copy();M=r['start_marginal']if side==0 else r['end_marginal']
   for i,(l,h)in enumerate(M):k=bisect_left(pos,i);lo[k]+=l;hi[k]+=h
   hit=[F(0)]*(N+1)
   for s,e,l,h in r['hits']:hit[bisect_left(pos,s if side==0 else e)]+=h
   groups={}
   for i,y in enumerate(hit):
    if not y:continue
    a=min(F(1),y*S/lo[i])if lo[i]else F(1)
    if a not in groups:groups[a]=[0,0]
    groups[a][0]+=lo[i];groups[a][1]+=hi[i]
   values=sorted(groups,reverse=True);A=F(0);cumlo=cumhi=0;z=F(0)
   for i,a in enumerate(values):
    x,y=groups[a];cumlo+=x;cumhi+=y
    m=min(F(1),F(cumhi,S),1-F(sum(lo)-cumlo,S))
    # Positive monotone upper of each threshold tail, exact source
    # observed hit mass / old QFC event probability; t=1 dominates all
    # smaller rates. Coupling may even know the answer (relaxation).
    for key,Q,ids in r['events']:
     d=F(len(ids),N);q=lam/Q;assert 0<=q*d<1
     m=(1-q*d)*m+q*min(m,d);assert 0<=m<=1
    z+=(a-(values[i+1]if i+1<len(values)else F(0)))*m
   z=min(F(1),z);v=z/r['direct'][0];W.append((v,v));mean+=float(v);C+=v>1
  Q=fit_rate(W,24);U=min(x[3]for x in Q)/2**24
  O.append(dict(side='start'if side==0 else'end',all_outer_rate_source_raw_upper=U,mean_relative_oracle_upper=mean/len(P),frames_oracle_can_increase_target=C))
 R=dict(scope='true query-neutral fixed same-axis within-cut prior conditional; arbitrary target-aware adaptive couplings and coupling rates per observed event relaxed. Complete source proper old outer mixture all shared gamma upper, no new coupling implementation; no switching-axis or arbitrary model impossibility.',frames=len(P),models=O,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase483_all_same_axis_oracle.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
