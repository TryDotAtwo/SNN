"""Exact FIT target likelihood matrix for active WMP1 program-ticket certification.
Only derived rational probabilities and feature exponents; no raw q/table/answer output.
"""
import json,math,hashlib,time,gzip
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
from multiworld_role_learner import read
from multiworld_role_deploy import load,pack
from native_span_roles import terms
from wtq_grouped_certify import lnf,S,LN2

def export(path,prefix,arm,variant="refined"):
 t=time.perf_counter();D=read(path);base=Path(prefix+'_base.bin').read_bytes();module=Path(prefix+'_'+arm+('_'+variant if variant else '')+'.bin').read_bytes();M=load(pack(base,module));rows=Counter();n=0;L={"independent":[0,0],"tied":[0,0]}
 for gid,q,W in D:
  e=[0]*len(M.k);words=set(terms(q))
  for w,j,s in M.F:
   if w in words:e[j]+=s
  out=[]
  for T,y in W:
   b=M.B.p(y);G=M.world(q,T);p=[b]+[Q(M.noise,256)*g.get(y,Q(0))+Q(256-M.noise,256)*b for g in G];out.append(p)
  V0=[(tuple(z),tuple(e))for z in out];V1=[(tuple(math.prod(x[j]for x in out)for j in range(len(M.k))),tuple(e))]
  m=min(e);a=[k<<(x-m)for x,k in zip(e,M.k)];den=sum(a)
  for mode,V in [('independent',V0),('tied',V1)]:
   for p0,_ in V:
    q=sum(k*x for k,x in zip(a,p0))/den;l,h=lnf(q);L[mode][0]+=l;L[mode][1]+=h
  V=V1 if arm=='tied'else V0;rows.update(V);n+=len(V)
 # Fixed header and role/noise fields; active program and feature owner
 # fees can drop when ticket zero, fixed uint16 index width unaffected.
 from multiworld_role_learner import descriptor
 fee=[0]+[len(descriptor(p))+2 for p in M.P]
 for w,j,s in M.F:fee[j]+=len(w.encode())+5
 obj=dict(arm=arm,variant=variant,raw_nll_cert={k:[-v[1]/S,-v[0]/S]for k,v in L.items()},raw_fixed_log_intervals={k:[str(x)for x in v]for k,v in L.items()},D=256,K=len(M.k),incumbent=M.k,wire_fixed_bytes=31,active_bytes=fee,actual_wire_bytes=len(module),row_count=n,unique_rows=len(rows),exact_source_sha=hashlib.sha256(Path(path).read_bytes()).hexdigest(),module_sha=hashlib.sha256(module).hexdigest(),rows=[dict(p=[[str(x.numerator),str(x.denominator)]for x in p],exponents=list(e),weight=w)for(p,e),w in rows.items()],seconds=time.perf_counter()-t,scope='derived FIT rational target probabilities only; no heldout, no raw source records')
 assert obj['wire_fixed_bytes']+sum(fee[j]for j,k in enumerate(M.k)if k)==len(module)
 out=prefix+'_'+arm+'_matrix.json.gz';Path(out).write_bytes(gzip.compress(json.dumps(obj,separators=(',',':')).encode(),mtime=0));print({k:v for k,v in obj.items()if k!='rows'},flush=True);print(out,Path(out).stat().st_size)
if __name__=='__main__':
 import sys
 export(*sys.argv[1:])
