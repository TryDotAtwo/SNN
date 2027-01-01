"""Actual neutral all-use causal previous-fragment role atlas on proper
prequery prior. Complete physical rows, joint/query/conditional/paired
derivative and safe single-row all-rate bounds. Data-derived priced
role-map proposals only; not an exact multi-row optimum.
"""
from pathlib import Path
from fractions import Fraction as F
from bisect import bisect_left
from collections import defaultdict,Counter
from relative_pointer_packet import Budget
from prequery_interval_role_training import Atlas,Frame
from phase478_joint_query_target_fit import wire
from causal_native_package import Reader,blob
import pickle,json,time,sys,resource
def main(sec):
 t=time.monotonic();P=pickle.loads(Path('phase476_prequery_marginals.private.bin').read_bytes());r=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert r.raw(4)==b'QFC1';g=F(r.uint(),r.uint());S=1<<44;T=1<<24
 avail=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024
 B=Budget(sys.maxsize,avail//8,1<<20,sec)
 with Atlas(B,24,len(P),g,'actual_phase476','actual_RNS6_RBC2',owner_certified=True)as A:
  for i,r in enumerate(P):
   N=len(r['positions']);M=[]
   for k in ('start_marginal','end_marginal'):
    lo=[0]*(N+1);hi=lo.copy()
    for j,(l,h)in enumerate(r[k]):
     a=bisect_left(r['positions'],j);lo[a]+=l;hi[a]+=h
    M.append(tuple((F(l,S),F(h,S))for l,h in zip(lo,hi)))
   X=Frame(r['length'],r['positions'],r['events'],tuple((s,e,(l,h))for s,e,l,h in r['hits']),r['target_prior'],r['direct'],*M,True)
   A.add(X,owner_certified=True)
   if (i+1)%100==0:print('frames',i+1,'seconds',time.monotonic()-t,flush=True)
  def fee(k,r):return 8*len(blob(wire(0,{k:r+1},F(1),F(1))))
  O=A.offers(fee);by=defaultdict(list);C=Counter()
  for x in O:
   by[x.key].append(x);C['rows']+=1;C['positive_joint_paid_upper']+=x.paid_upper>0
   C['positive_conditional_derivative']+=x.conditional[0]>0;C['positive_paired_derivative']+=x.paired[0]>0
  # Propose actual rounded robust best per-key operation versus each
  # neutral/global default. Incremental BYTE cost only a proposal rule,
  # not a derivative-based impossibility. Keep distinct objectives.
  maps=[]
  for name,field in (('joint_route','derivative'),('conditional_route','conditional'),('paired_route','paired')):
   for default in (0,1):
    R={}
    for key,L in by.items():
     best=max(L,key=lambda x:(getattr(x,field)[0],-x.role));old=next((x for x in L if x.role+1==default),None)
     gain=getattr(best,field)[0]-(getattr(old,field)[1]if old is not None else 0)
     add=8*(len(wire(default,{key:best.role+1},F(1),F(1)))-len(wire(default,{},F(1),F(1))))
     if gain>add*T and best.role+1!=default:R[key]=best.role+1
    if R:maps.append((name+'_d'+str(default),default,R))
  Path('phase478_route_candidates.private.bin').write_bytes(pickle.dumps(maps))
  R=dict(scope='actual complete all-use neutral causal preceding-fragment role atlas for four endpoint regions, safe single-row all-rate upper, source derivative proposes priced multi-row maps only; no heldout or multirow optimum',counts=dict(C,keys=len(by)),baseline=A.baseline(),top_single_paid_upper=max(0,max(x.paid_upper for x in O)/T),proposals=[dict(name=n,default=d,rows=len(r))for n,d,r in maps],seconds=time.monotonic()-t,budget=B.receipt(),RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  Path('phase481_causal_role_atlas.json').write_text(json.dumps(R,indent=2,default=str));print(json.dumps(R,default=str))
if __name__=='__main__':main(float(sys.argv[1]))
