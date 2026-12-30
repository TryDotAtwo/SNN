"""Diagnostic continuous entropy-head upper bounds; no new deployment/tuning.
Same exact-mask input as typed_categorical_path, same graph walks. All complete outputs from raw.
"""
import base64,json,math,time,sys
import numpy as np
from typed_categorical_path import collect,parity
from lexical_edges import var
def optimize(Y,P,W,threshold):
    # mixture over S rows, each row a normalized distribution over output literals and proper BG.
    V=len(set(Y));v={y:i for i,y in enumerate(sorted(set(Y)))};labels=np.array([v[y] for y in Y])
    W=np.asarray(W,dtype=np.float64);S=W.shape[1];q=np.ones((S,V+1))/(V+1);logP=np.log(P);base=logP.sum()
    # Explicit finite iteration safety cap from remaining numerical work budget, return interval not optimum.
    # Stop when tangent gap pays less than min code bit ln2, or enough to exclude candidate.
    for step in range(4096):
      yy=q[:,labels].T+P[:,None]*q[None,:,V];p=(W*yy).sum(1)
      l=float(np.log(p).sum());d=np.zeros_like(q)
      for s in range(S):
        u=W[:,s]/p;d[s,:V]=np.bincount(labels,weights=u,minlength=V);d[s,V]=(u*P).sum()
      gap=float(d.max(1).sum()-(q*d).sum());gap=max(0.,gap)
      if gap<threshold:break
      z=q*d;den=z.sum(1,keepdims=True);q=np.divide(z,den,out=q.copy(),where=den>0)
    return dict(raw_gain=l-base,upper_raw_gain=l-base+gap,gap=gap,steps=step+1)
def main(docs,aff,typed):
 t0=time.perf_counter();ds=[base64.b64decode(x) for x in json.load(open(docs))['docs_base64']]
 Y,P,gr=collect(ds,json.load(open(aff)),json.load(open(typed)));n=len(Y);cues=sorted(set(c for s,t,g,C,cs in gr for c in cs))
 # Numerical tangent gap below a single data-derived code bit is resolution, NOT exact interval cert.
 lim=math.log(2);free=optimize(Y,P,np.ones((n,1)),lim);bestb=None;bestp=None;calls=0;flat=0
 cache={};skipped=0;worstgap=0.
 for cue in cues:
    w=np.array([cue in cs for s,t,g,C,cs in gr],dtype=float)
    def candidate(w):
      nonlocal worstgap
      k=w.tobytes()
      if k not in cache:
        z=optimize(Y,P,np.stack([1-w,w],1),lim)
        cache[k]=z;worstgap=max(worstgap,z['gap'])
      z=dict(cache[k]);z['cue_literal_bytes']=len(var(len(cue)))+len(cue);z['max_raw_extra_over_incumbent']=z['upper_raw_gain']-free['raw_gain']
      return z
    z=candidate(w)
    if bestb is None or z['upper_raw_gain']>bestb['upper_raw_gain']:bestb=z
    W=np.zeros(n)
    for i,(s,t,g,C,cs) in enumerate(gr):
      if cue not in cs:continue
      gg={u:[(v,cue in r) for v,r in E] for u,E in g.items()};W[i],ok=parity(gg,s,t,True,C);calls+=1;flat+=ok
    z=candidate(W)
    if bestp is None or z['upper_raw_gain']>bestp['upper_raw_gain']:bestp=z
 print(json.dumps(dict(statefree=free,best_bag_upper=bestb,best_path_upper=bestp,unique_vectors=len(cache),max_gap=worstgap,first_hit_solves=calls,flat=flat,wall_s=time.perf_counter()-t0),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
