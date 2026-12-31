"""Proper causal native renewal mixture, exact observed-prefix DAG.
Each boundary chooses one offered native atom or one base byte.
Observed suffix fixes every proposal; latent segment paths share raw causal state.
"""
import math,time,hashlib,json
from collections import defaultdict
import numpy as np
from native_em import nested
from mixed_native_lm import load_docs,split,proposals,base_arrays,ratios,cpwire
from mixed_native_deploy import unpack
from gsm_arithmetic_deploy import packbase
from pretrain_record_objects_offer import Offer
def graph(d,L,M,E):
    es=ratios(d,L,M,E);edges={}
    pts={0,len(d)}
    for p,la,lb,ga,gb,ra,rb in es:
        aa=min(len(d),p+la);bb=min(len(d),p+lb)
        if ga and math.isfinite(ra):pts.add(aa)
        if gb and math.isfinite(rb):pts.add(bb)
        pts.add(p);edges[p]=(aa,bb,ga,gb,ra,rb)
    pts=sorted(pts);idx={p:i for i,p in enumerate(pts)}
    O=[]
    for i,p in enumerate(pts[:-1]):
        if p not in edges:O.append(None);continue
        aa,bb,ga,gb,ra,rb=edges[p]
        O.append((idx.get(aa,-1),idx.get(bb,-1),ga,gb,ra,rb))
    return O
def graph_score(G,a,b,order,post=False):
    N=len(G)+1;F=[-math.inf]*N;F[0]=0.;E=[None]*len(G)
    for i,g in enumerate(G):
        if g is None:
            F[i+1]=float(np.logaddexp(F[i+1],F[i]));continue
        ia,ib,ga,gb,ra,rb=g
        x=ga*a/256;y=gb*b/256
        ua=math.log(x)+(math.log1p(-y) if order else 0.)+ra if x and math.isfinite(ra) else -math.inf
        ub=math.log(y)+(math.log1p(-x) if not order else 0.)+rb if y and math.isfinite(rb) else -math.inf
        u0=math.log1p(-x)+math.log1p(-y)
        F[i+1]=float(np.logaddexp(F[i+1],F[i]+u0))
        if ia>=0 and math.isfinite(ua):F[ia]=float(np.logaddexp(F[ia],F[i]+ua))
        if ib>=0 and math.isfinite(ub):F[ib]=float(np.logaddexp(F[ib],F[i]+ub))
        E[i]=(ia,ib,ua,ub,u0)
    if not post:return F[-1]
    R=[-math.inf]*N;R[-1]=0.;stats=[]
    for i in range(len(G)-1,-1,-1):
        g=G[i]
        if g is None:R[i]=R[i+1];continue
        ia,ib,ua,ub,u0=E[i]
        x=ua+R[ia] if ia>=0 else -math.inf;y=ub+R[ib] if ib>=0 else -math.inf;z=u0+R[i+1]
        R[i]=float(np.logaddexp(np.logaddexp(x,y),z))
        w=F[i]-F[-1]
        stats.append((g[2],g[3],math.exp(w+x),math.exp(w+y),math.exp(w+z)))
    assert abs(R[0]-F[-1])<1e-8
    return F[-1],stats
def opt(Gs,o):
    a=b=256;trail=[];seen=set()
    def best(g,s,f):
        z=g>0;g=g[z];s=s[z];f=f[z]
        if not len(g):return 0
        def obj(k):
            x=g*k/256
            with np.errstate(divide='ignore',invalid='ignore'):
                return float(np.sum(np.where(s>0,s*np.log(x),0.)+f*np.log1p(-x)))
        lo=1;hi=256
        while lo<hi:
            m=(lo+hi)//2
            if obj(m+1)>obj(m):lo=m+1
            else:hi=m
        return lo
    while (a,b) not in seen:
        seen.add((a,b));tot=0.;S=[]
        for G in Gs:
            v,s=graph_score(G,a,b,o,True);tot+=v;S.extend(s)
        trail.append(dict(a=a,b=b,gain=tot))
        A=np.array(S).reshape(-1,5);ga,gb,wa,wb,w0=A.T
        aa=best(ga,wa,w0+(wb if not o else 0.));bb=best(gb,wb,w0+(wa if o else 0.))
        if (aa,bb)==(a,b):break
        a,b=aa,bb
    final=max(trail,key=lambda q:q['gain'])
    return final,trail
def make(D,B,aw,cw,ow,S):
    H=[];base=defaultdict(float);N=0
    for s,d in D:
        L,M=base_arrays(d,B,S=S);E=proposals(d,aw,cw,ow);H.append((s,graph(d,L,M,E)));base[s]-=L[-1];N+=len(d)
    return H,dict(base),N
def main():
    t=time.perf_counter();D=[(s,d) for s,d in load_docs() if split(d)!=0]
    F=[(s,d) for s,d in D if nested(d)!=0];V=[(s,d) for s,d in D if nested(d)==0]
    w=open('EM_initial.bin','rb').read();B,a,b,order,A,O=unpack(w);B=B[0];S=tuple(O.delimiters)
    aw=open('gsm_joint.bin','rb').read();cw=open('gsm_compose.bin','rb').read();ow=open('record_offer.bin','rb').read()
    G,base,N=make(F,B,aw,cw,ow,S);print('graph',len(G),sum(len(x) for _,x in G),N,'time',time.perf_counter()-t,flush=True)
    opts=[]
    for o in (0,1):
        sel,trace=opt([g for s,g in G],o);a,b=sel['a'],sel['b'];wire=b'MNL2'+cpwire([packbase(B,4)],a,b,o,aw,cw,ow)[4:]
        name=f'RENEWAL_{o}.bin';open(name,'wb').write(wire)
        row={**sel,'order':o,'trace':trace,'wire_bytes':len(wire),'sha':hashlib.sha256(wire).hexdigest(),'priced':sum(base.values())-sel['gain']+len(wire)*8*math.log(2),'file':name}
        opts.append(row);print('arm',row,flush=True)
    winner=min(opts,key=lambda r:r['priced'])
    frozen=dict(arms=opts,winner=winner,fit_base=base,fit_bytes=N)
    open('native_renewal_freeze.json','w').write(json.dumps(frozen,indent=2));print('frozen',winner,flush=True)
    V,base,N=make(V,B,aw,cw,ow,S)
    for row in opts:
        g=defaultdict(float)
        for s,G in V:g[s]+=graph_score(G,row['a'],row['b'],row['order'])
        row['dev_gain_by_src']=dict(g);row['dev_gain']=sum(g.values());row['dev_bpb']=(sum(base.values())-sum(g.values()))/(N*math.log(2))
    open('native_renewal_result.json','w').write(json.dumps(dict(frozen=frozen,dev_base=base,dev_bytes=N,seconds=time.perf_counter()-t),indent=2));print('RESULT',opts,flush=True)
if __name__=='__main__':main()
