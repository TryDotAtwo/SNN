"""Input-derived hierarchy of byte types and exact raw grammar offers.
All code/type/weight/length/gate bytes charged; native scoring authoritative."""
import numpy as np
from scipy.cluster.hierarchy import linkage,cut_tree
from collections import Counter
from pathlib import Path
from dataclasses import replace
from fractions import Fraction as F
from time import perf_counter
import json,hashlib,sys,resource,subprocess,math
from weighted_grammar_codec import RawGrammar,compile_table
from weighted_composition_chart import Weighted,canonical_weight
from binary_composition_learning import Model,normalize
from raw_lexical_odds import put
from ppm_interval_fit import bound
def main(raw,out,seconds):
    t=perf_counter();end=t+float(seconds);x=Path(raw).read_bytes();n=len(x)
    old=json.load(open('pg1727_ppm_copy_result.json'));base=old['base'];assert n==435294
    # Same selected base history and exact earlier strong copy comparator.
    d,cap=base['depth'],base['capacity'];z=np.frombuffer(x,dtype=np.uint8).astype(np.int64)
    counts=np.bincount(z,minlength=256);matrix=np.bincount(z[:-1]*256+z[1:],minlength=65536).reshape(256,256)
    # Hellinger feature embedding of Jeffreys-smoothed conditional left
    # and right distributions. No manual byte grouping or heldout.
    P=matrix.astype(float)+.5;L=P/P.sum(axis=1,keepdims=True);R=P.T/P.T.sum(axis=1,keepdims=True)
    tree=linkage(np.concatenate([np.sqrt(L),np.sqrt(R)],axis=1),method='ward')
    avail=int(next(s.split()[1]for s in open('/proc/meminfo')if s.startswith('MemAvailable:')))*1024//2
    max_table=max(0,avail-cap-64*n);resource.setrlimit(resource.RLIMIT_AS,(avail,avail))
    tickets=tuple(map(int,2*counts+1));N=(n-1).bit_length();den0=old['best']['a']+old['best']['b'];gates=sorted(set([den0]+[1<<i for i in range(1,N+1)]),key=lambda d:(abs(math.log2(d/den0)),d))
    offers=[];prep=[];c=1;prev=0.;lastK=3;tmp=Path(out+'_tables');tmp.mkdir(exist_ok=True)
    # Reserve score time estimated from the previous actual native COPY
    # scoring full stage and its complete candidate count (conservative
    # accounting, only ordering; no unexplored candidate excluded by it).
    unit=old['copy_seconds']/old['candidate_count']
    while c<=min(256,int(np.count_nonzero(counts))) and perf_counter()<end:
      if c==1:types=(0,)*256
      else:
        aa=cut_tree(tree,n_clusters=[c]).reshape(-1);order={v:i for i,v in enumerate(sorted(set(aa),key=lambda j:int(np.where(aa==j)[0][0])))};types=tuple(order[v]for v in aa)
      zz=np.asarray(types)[z];Q=np.bincount(zz[:-1]*c+zz[1:],minlength=c*c).reshape(c,c)
      e={(i,j):int(round(math.log2((2*int(Q[i,j])+1))))for i in range(c)for j in range(c)}
      E={p:v for p,v in e.items()if v};M=Model(tuple(bytes([i])for i in range(c)),normalize((1,)*c),{});W=canonical_weight(Weighted(M,E))
      for k in (2,3):
        if perf_counter()+max(prev,unit)*(1+len(offers))>end:break
        s=perf_counter();A=RawGrammar(W,types,tickets,{k:1},(den0-1,1));data,h=compile_table(A,max_table)
        if data is None:prep.append(dict(C=c,K=k,status=h));continue
        prev=perf_counter()-s;prep.append(dict(C=c,K=k,compiler=h,seconds=prev,weight_entries=len(W.exponents)))
        # Offer every dyadic gate in prior-derived proximity order, only
        # complete scored prefix of this menu counts.
        for g in gates:
          a=g-1;b=1;V=replace(A,gate=(a,b));w=V.pack();p=tmp/f'c{c}_k{k}_g{g}.bin'
          import struct
          q=bytearray(data);q[20:36]=struct.pack('<QQ',a,b);p.write_bytes(q)
          offers.append((p,w,c,k,g))
      c*=2
    # Interleave classes and lengths by gate order, not all of one model
    # before any other. Actual executable reports completed prefix.
    order={q:i for i,q in enumerate(gates)};offers.sort(key=lambda u:(order[u[4]],u[2],u[3]))
    paths=[str(p)for p,*_ in offers];remain=end-perf_counter();result=dict(scope='FIT only, finite offered learned hard-type hierarchy; no hidden row fit',raw_sha=hashlib.sha256(x).hexdigest(),base=base,prep=prep,generated=len(offers),strong_copy_paid_gain=old['best']['paid_display'])
    if not paths or remain<=0:result.update(status='no complete offer',seconds=perf_counter()-t);Path(out+'_result.json').write_text(json.dumps(result,indent=2));return
    rawlog=subprocess.check_output(['./weighted_grammar_native',raw,str(d),str(cap),str(remain),*paths],text=True,timeout=max(.001,remain+2));Path(out+'_native.jsonl').write_text(rawlog);J=[json.loads(s)for s in rawlog.splitlines()]
    a,b=bound(J[0]);assert max(a,F(base['raw_NLL'][0]))<=min(b,F(base['raw_NLL'][1]))
    E={str(p):(w,c,k,g)for p,w,c,k,g in offers};rows=[];best=None
    for q in J:
      k=q.get('kind')
      if k not in E:continue
      w,c,k0,g=E[k];a,b=bound(q);cp=b'WGPP'+put(len(w))+w+put(d)+put(cap);fee=8*(len(cp)-base['bytes']);iv=(a-fee,b-fee)
      row=dict(C=c,length=k0,gate=g,bytes=len(cp),paid_gain=list(map(str,iv)),paid_display=list(map(float,iv)),seconds=q['seconds']);rows.append(row)
      if best is None or iv[0]>best[0][1]:best=(iv,cp,row)
    result.update(completed=len(rows),rows=rows,best=best[2]if best else None,accept=bool(best and best[0][0]>0),qualifies=bool(best and best[0][0]>F(str(old['best']['paid_display'][1]))),seconds=perf_counter()-t)
    if result['accept']:Path(out+'_best.bin').write_bytes(best[1])
    Path(out+'_result.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items()if k not in ('prep','rows','base')})
if __name__=='__main__':main(*sys.argv[1:])
