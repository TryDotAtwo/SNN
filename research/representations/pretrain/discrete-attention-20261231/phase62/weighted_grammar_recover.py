"""Reconstruct portable candidate bytes from deterministic input-only proposal
and already completed native aggregate. Never reruns native score."""
from pathlib import Path
from fractions import Fraction as F
from dataclasses import replace
from scipy.cluster.hierarchy import linkage,cut_tree
import numpy as np,math,json,hashlib,struct,sys
from weighted_grammar_codec import RawGrammar,compile_table
from weighted_composition_chart import Weighted,canonical_weight
from binary_composition_learning import Model,normalize
from raw_lexical_odds import put
from ppm_interval_fit import bound as oldbound
def bound(q):
    q=dict(q)
    for k in ('lo_m','lo_e','hi_m','hi_e'):q[k]=int(q[k])
    return oldbound(q)
def main(raw,out):
    x=Path(raw).read_bytes();z=np.frombuffer(x,dtype=np.uint8).astype(np.int64);n=len(z);J=[json.loads(s)for s in Path(out+'_native.jsonl').read_text().splitlines()]
    old=json.load(open('pg1727_ppm_copy_result.json'));base=old['base'];d,cap=base['depth'],base['capacity'];l,u=bound(J[0]);assert max(l,F(base['raw_NLL'][0]))<=min(u,F(base['raw_NLL'][1]))
    counts=np.bincount(z,minlength=256);matrix=np.bincount(z[:-1]*256+z[1:],minlength=65536).reshape(256,256);P=matrix.astype(float)+.5;L=P/P.sum(axis=1,keepdims=True);R=P.T/P.T.sum(axis=1,keepdims=True);tree=linkage(np.concatenate([np.sqrt(L),np.sqrt(R)],axis=1),method='ward')
    groups={};T=tuple(map(int,2*counts+1));rows=[];best=None;data={}
    for q in J:
      name=q.get('kind','')
      if not name.startswith(out+'_tables/'):continue
      p=Path(name);c,k,g=map(int,[p.stem.split('_')[0][1:],p.stem.split('_')[1][1:],p.stem.split('_')[2][1:]])
      if c not in groups:
        if c==1:types=(0,)*256
        else:
          aa=cut_tree(tree,n_clusters=[c]).reshape(-1);order={v:i for i,v in enumerate(sorted(set(aa),key=lambda j:int(np.where(aa==j)[0][0])))};types=tuple(order[v]for v in aa)
        zz=np.asarray(types)[z];Q=np.bincount(zz[:-1]*c+zz[1:],minlength=c*c).reshape(c,c)
        e={(i,j):int(round(math.log2((2*int(Q[i,j])+1))))for i in range(c)for j in range(c)};M=Model(tuple(bytes([i])for i in range(c)),normalize((1,)*c),{});W=canonical_weight(Weighted(M,{p:v for p,v in e.items()if v}));groups[c]=(types,W)
      types,W=groups[c];A=RawGrammar(W,types,T,{k:1},(g-1,1));w=A.pack()
      if (c,k)not in data:
        b,s=compile_table(A,1<<30);assert b;data[c,k]=(b,s)
      b,s=data[c,k];v=bytearray(b);v[20:36]=struct.pack('<QQ',g-1,1);assert bytes(v)==p.read_bytes()
      cp=b'WGPP'+put(len(w))+w+put(d)+put(cap);fee=8*(len(cp)-base['bytes']);a,b=bound(q);iv=(a-fee,b-fee)
      row=dict(C=c,length=k,gate=g,bytes=len(cp),paid_gain=list(map(str,iv)),paid_display=list(map(float,iv)),seconds=q['seconds']);rows.append(row)
      if best is None or iv[0]>best[0][1]:best=(iv,cp,row)
    result=dict(scope='reconstructed earlier complete native FIT-only scores; no rescore; source-adjacency hard type initial menu, no hidden operation-row fit',raw_sha=hashlib.sha256(x).hexdigest(),base=base,completed=len(rows),actual_native_seconds=J[-1]['total_seconds'],native_ppm_state=J[1],compiler_routes={str(k):s for k,(b,s)in data.items()},rows=rows,best=best[2],accept=best[0][0]>0,qualifies=best[0][0]>F(str(old['best']['paid_display'][1])),strong_copy_paid_gain=old['best']['paid_display'],note='Original Python postprocess rejected integer strings after completed native job; initial proposal preparation wall unavailable, reconstruction not score replay. Native time alone does not include preparation.')
    if result['accept']:Path(out+'_best.bin').write_bytes(best[1])
    Path(out+'_result.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items()if k not in ('rows','base')})
if __name__=='__main__':main(*sys.argv[1:])
