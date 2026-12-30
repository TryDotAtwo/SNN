"""Joint birth of a raw conditional program-output dictionary and operation gate.
No gold target spans or labels. Each row=(visible causal gate key, native causal value,
observed next symbol, frozen strict-prefix positive background mass). Fixed future state
trajectories are REQUIRED at inference/training: the readout cannot change transitions.
Scores and LP calculations here are numerical, not formal interval certificates.
"""
from collections import defaultdict
import math,numpy as np,time

def fit(rows,D,gate_bits,value_bits,*,overhead_bits=0,lp_time=None,exact_budget=None):
    """Optimize NLL minus explicit code bits converted to nats (except constant background).
    Return feasible rounded checkpoint and a checked numerical relaxation bound. Full finite
    enumeration of gates is a mathematically exact fallback (not launched by this function).
    LP only when caller budgets time. No automatic assumption that relaxation is integral.
    """
    if D<2 or min(gate_bits,value_bits,overhead_bits)<0:raise ValueError('invalid code/precision')
    Z,V={},{};obs=defaultdict(list);labels=defaultdict(set)
    for z,v,y,p in rows:
        if type(z) is not int or z<0 or type(y) is not int or y<0 or (v is not None and (type(v) is not int or v<0)):raise ValueError('requires stable nonnegative integer symbol/feature IDs; None is inactive')
        if not(0<p<=1):raise ValueError('nonpositive background')
        if v is None:continue
        z=Z.setdefault(z,len(Z));v=V.setdefault(v,len(V))
        obs[z,v].append((y,p));labels[v].add(y)
    ZZ=[key for key,i in sorted(Z.items(),key=lambda e:e[1])];VV=[key for key,i in sorted(V.items(),key=lambda e:e[1])]
    rG=gate_bits*math.log(2);rF=value_bits*math.log(2);fixed=overhead_bits*math.log(2)
    GL={z:list(range(D)) for z in range(len(Z))}; FL={v:[None]+sorted(labels[v]) for v in range(len(V))}
    E={};ZV=defaultdict(list);VZ=defaultdict(list)
    for (z,v),rr in obs.items():
        N=len(rr);labs=FL[v];idv={y:i for i,y in enumerate(labs)};A=np.zeros((D,len(labs)),dtype=float)
        for j in range(1,D):
            A[j,1:]=N*math.log1p(-j/D)
            slope=j/(D-j)
            for y,p in rr:A[j,idv[y]]+=math.log1p(slope/p)
        E[z,v]=A;ZV[z].append(v);VZ[v].append(z)
    def sizes():return (sum(map(len,GL.values())),sum(map(len,FL.values())),sum(a.size for a in E.values()))
    initial=sizes()
    # Each deleted label is dominated by local off for EVERY feasible choice elsewhere.
    while True:
        keepF={v:[0]+[i for i in range(1,len(ff)) if math.fsum(max(E[z,v][:,i]) for z in VZ[v])>rF]
               for v,ff in FL.items()}
        for v,keep in keepF.items():
            if len(keep)<len(FL[v]):
                FL[v]=[FL[v][i] for i in keep]
                for z in VZ[v]:E[z,v]=E[z,v][:,keep]
        keepG={z:[0]+[i for i in range(1,len(gg)) if math.fsum(max(E[z,v][i,:]) for v in ZV[z])>rG]
               for z,gg in GL.items()}
        changed=any(len(keepG[z])<len(GL[z]) for z in GL)
        for z,keep in keepG.items():
            if len(keep)<len(GL[z]):
                GL[z]=[GL[z][i] for i in keep]
                for v in ZV[z]:E[z,v]=E[z,v][keep,:]
        if not changed:break
    post=sizes();E={k:a for k,a in E.items() if min(a.shape)>1}
    ZV={z:[v for v in vs if (z,v) in E] for z,vs in ZV.items()};VZ={v:[z for z in zs if (z,v) in E] for v,zs in VZ.items()}
    CG={z:np.array([0.]+[-rG]*(len(g)-1)) for z,g in GL.items()};CF={v:np.array([0.]+[-rF]*(len(f)-1)) for v,f in FL.items()}
    def local(Zs,Vs):
        # global best of each coordinate block, monotone from BOTH seeds; update only on strict gain.
        prior=set()
        while True:
            signature=(tuple(Zs.values()),tuple(Vs.values()))
            if signature in prior:break  # pathological floating-order cycle; feasible still, not exact certificate
            prior.add(signature)
            ch=False
            for z,vs in ZV.items():
                val=CG[z].copy()
                for v in vs:val+=E[z,v][:,Vs[v]]
                i=int(np.argmax(val))
                if val[i]>val[Zs[z]]:Zs[z]=i;ch=True
            for v,zs in VZ.items():
                val=CF[v].copy()
                for z in zs:val+=E[z,v][Zs[z],:]
                i=int(np.argmax(val))
                if val[i]>val[Vs[v]]:Vs[v]=i;ch=True
            if not ch:break
        data=math.fsum(a[Zs[z],Vs[v]] for (z,v),a in E.items())
        cost=sum(bool(a) for a in Zs.values())*rG+sum(bool(a) for a in Vs.values())*rF
        return data-cost,data,cost,dict(Zs),dict(Vs)
    # two stars per edge costs allocated once, weighted by observed counts (not a fitted prior).
    optV={};ub=0
    for v,ls in FL.items():
        b=CF[v].copy()
        for z in VZ.get(v,()):
            share=len(obs[z,v])/sum(len(obs[z,w]) for w in ZV[z])
            b+=np.max(E[z,v]+share*CG[z][:,None],axis=0)
        optV[v]=int(np.argmax(b));ub+=float(max(b))
    off={z:0 for z in GL};current=local(dict(off),dict(optV))
    if current[0]<0:current=(0.,0.,0.,dict(off),{v:0 for v in FL})
    # Connected components independent BEFORE the one global activation header. Admitted
    # exact enumeration uses the cheaper incidence orientation; graph width can still explode.
    import itertools
    components=[];seen=set()
    for zi in GL:
        if zi in seen or not ZV.get(zi):continue
        aa={zi};bb=set();stack=[zi];seen.add(zi)
        while stack:
            z=stack.pop()
            for v in ZV[z]:
                if v in bb:continue
                bb.add(v)
                for zz in VZ[v]:
                    if zz not in aa:aa.add(zz);seen.add(zz);stack.append(zz)
        aa=sorted(aa);bb=sorted(bb);gzN=math.prod(len(GL[z]) for z in aa);fvN=math.prod(len(FL[v]) for v in bb)
        gwork=gzN*(len(aa)+sum((1+len(VZ[v]))*len(FL[v]) for v in bb))
        fwork=fvN*(len(bb)+sum((1+len(ZV[z]))*len(GL[z]) for z in aa))
        components.append((aa,bb,gwork<=fwork,min(gwork,fwork),gzN if gwork<=fwork else fvN))
    budget=initial[2] if exact_budget is None else exact_budget  # optional cost envelope in table-cell work units
    if budget<0:raise ValueError('negative exact_budget')
    projected=sum(part[3] for part in components);complete=(projected<=budget);visits=0
    if complete:
        gg={z:0 for z in GL};ff={v:0 for v in FL}
        for aa,bb,left,work,faces in components:
            best=0.;gopt=[0]*len(aa);fopt=[0]*len(bb)
            if left:
                for ids in itertools.product(*(range(len(GL[z])) for z in aa)):
                    for z,j in zip(aa,ids):gg[z]=j
                    s=math.fsum(CG[z][gg[z]] for z in aa);fids=[]
                    for v in bb:
                        val=CF[v].copy()
                        for z in VZ[v]:val+=E[z,v][gg[z],:]
                        u=int(np.argmax(val));fids.append(u);s+=val[u]
                    if s>best:best=s;gopt=list(ids);fopt=fids
            else:
                for ids in itertools.product(*(range(len(FL[v])) for v in bb)):
                    for v,j in zip(bb,ids):ff[v]=j
                    s=math.fsum(CF[v][ff[v]] for v in bb);gids=[]
                    for z in aa:
                        val=CG[z].copy()
                        for v in ZV[z]:val+=E[z,v][:,ff[v]]
                        u=int(np.argmax(val));gids.append(u);s+=val[u]
                    if s>best:best=s;gopt=gids;fopt=list(ids)
            for z,j in zip(aa,gopt):gg[z]=j
            for v,j in zip(bb,fopt):ff[v]=j
            visits+=faces
        current=local(gg,ff);ub=current[0]
    lpstat=None;LPbound=None
    if not complete and E and lp_time is not None and ub>max(fixed,current[0]):
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
        def reserve(n):
            nonlocal nvar
            a=np.arange(nvar,nvar+n);nvar+=n;return a
        nvar=0;gz={z:reserve(len(GL[z])) for z in GL if ZV.get(z)};fv={v:reserve(len(FL[v])) for v in FL if VZ.get(v)}
        ep={k:reserve(e.size).reshape(e.shape) for k,e in E.items()};c=np.zeros(nvar)
        ri=[];ci=[];dt=[];rhs=[]
        def constraint(pos,neg,goal):
            row=len(rhs);rhs.append(goal)
            for j in pos:ri.append(row);ci.append(j);dt.append(1)
            for j in neg:ri.append(row);ci.append(j);dt.append(-1)
        for z,ii in gz.items():c[ii]=-CG[z];constraint(ii,[],1)
        for v,ii in fv.items():c[ii]=-CF[v];constraint(ii,[],1)
        msgrows={}
        for (z,v),ii in ep.items():
            c[ii]=-E[z,v]; s=len(rhs)
            for j,row in enumerate(ii):constraint(row,[gz[z][j]],0)
            m=len(rhs)
            for a,col in enumerate(ii.T):constraint(col,[fv[v][a]],0)
            msgrows[z,v]=(s,m,len(rhs))
        A=coo_matrix((dt,(ri,ci)),shape=(len(rhs),nvar)).tocsr()
        result=linprog(c,A_eq=A,b_eq=rhs,bounds=(0,None),method='highs',options={'time_limit':lp_time})
        lpstat={'status':result.status,'nvars':nvar,'nconstraints':len(rhs),'nnz':A.nnz,'iterations':result.nit}
        if result.x is not None:
            alt=local({z:int(np.argmax(result.x[gz[z]])) if z in gz else 0 for z in GL},
                      {v:int(np.argmax(result.x[fv[v]])) if v in fv else 0 for v in FL})
            if alt[0]>current[0]:current=alt
        if result.eqlin.marginals is not None:
            # For ANY real dual messages both signs give valid algebraic upper bound; choose
            # the tighter, rather than trusting solver sign or feasibility flag.
            msg=result.eqlin.marginals
            for sign in [1,-1]:
                cs={z:b.copy() for z,b in CG.items()};fs={v:b.copy() for v,b in CF.items()};bound=0.
                for (z,v),(s,m,e) in msgrows.items():
                    l=sign*msg[s:m];r=sign*msg[m:e];cs[z]+=l;fs[v]+=r
                    bound+=float(np.max(E[z,v]-l[:,None]-r[None,:]))
                bound+=math.fsum(max(v) for v in cs.values())+math.fsum(max(v) for v in fs.values())
                LPbound=bound if LPbound is None else min(LPbound,bound)
            ub=min(ub,LPbound)
    score,data,cost,gs,vs=current
    selected=score>fixed
    g={str(ZZ[z]):GL[z][j] for z,j in gs.items() if j} if selected else {}
    f={str(VV[v]):FL[v][j] for v,j in vs.items() if j} if selected else {}
    return {'D':D,'gate':g,'decoder':f},{'raw_gain':data if selected else 0.,'feasible_net':max(0.,score-fixed),'upper_net':max(0.,ub-fixed),
        'table_bits':(cost+fixed)/math.log(2) if selected else 0.,'lp':lpstat,'lp_upper_before_header':LPbound,
        'initial_dimensions':initial,'post_dimensions':post,'completed_exact_finite_search':complete,'assignments_scored':visits,'projected_cell_work':projected,'cell_work_budget':budget,'original_edges':len(obs),'retained_edges':len(E)}
