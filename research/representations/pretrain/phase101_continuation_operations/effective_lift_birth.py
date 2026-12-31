"""NCL2 independent effective boost support selection, singleton shadow.

Same causal base, arbitrary candidate macro lengths; no latent boundary
or duration must be guessed before operation birth. Aggregate-only whole
raw likelihood lower via positive hard-core renewal partition function.
Actual root wire fees, finite dyadic offer set, no raw-global optimum.
"""
from neutral_lift_birth import *
from dataclasses import dataclass

@dataclass(frozen=True)
class EffectiveCandidate:
    lengths:tuple
    boosts:tuple # (base context id, F effective boost)
    raw_lower:F
    paid_lower:F
    body:bytes
    method:str

def pack_effective(base,boosts,lengths,raw,method):
    A=tuple(sorted(boosts.items()));D=max(lengths)
    # Common primitive dyadic denominator; generic positive rational
    # factoring as LCM with explicit uint64 wire guard.
    from math import lcm,gcd
    v=lcm(*(t.denominator for _,t in A));U=tuple((i,int(v*t))for i,t in A)
    g=gcd(v,*(u for _,u in U));v//=g;U=tuple((i,u//g)for i,u in U)
    if not 0<v<1<<64 or any(not 0<u<1<<64 for _,u in U):return None
    L=[0]*(D+1);L[1]=1;body=body_wire(L,v,U)
    return EffectiveCandidate(tuple(sorted(set(lengths))),A,raw,raw-8*cp_fee(base,body),body,method)

def denom_upper(N,x,inv):
    # Jensen plus log(1+t) <= t-t²/[2(1+t)] from integral.
    return (x-x*x/(2*(N+x)))*inv

@lru_cache(None)
def coeff(l,t,p):
    # Independent relative-numerator hard-core recurrence:
    # H_i/H_(i+1)>=1+t c_i/(1+t)^(l-1), and residue-class lower.
    a=log2lo(1+t/(1+t)**(l-1),p);b=log2lo(1+t,p)/l
    return max(a,b)

def raw_bound(C,E,l,t,N,inv,p):
    return C*coeff(l,t,p)-denom_upper(N,t*E,inv)

def mixed_bound(entries,N,inv,p):
    """General distinct length and unequal odds. Every length group
    has exclusive observed word mass≤1 per onset. With T=sum per-length
    max boost, hard-core r_i≤1+T; strict terminal handled as a short
    arc, no future denominator beyond observed end."""
    T=defaultdict(F);C=F(0);E=F(0);M=F(0)
    for l,t,c,e in entries:T[l]=max(T[l],t);E+=t*e;M+=t*c
    z=sum(T.values());L=max(T)
    if len(T)==1:
        l=L
        a=sum(c*log2lo(1+t/(1+z)**(l-1),p)for l,t,c,e in entries)
        b=sum(c*log2lo(1+t,p)/L for l,t,c,e in entries)
    else:
        S=sum(t/(1+z)**(l-1)for l,t in T.items())
        a=log2lo(1+S,p)/S*sum(c*t/(1+z)**(l-1)for l,t,c,e in entries)
        b=log2lo(1+z,p)/(z*L)*M
    return max(a,b)-denom_upper(N,E,inv)

def max_cert_power(C,E,l):
    # For recurrence numerator≤C ln2≤C nats; denominator upper used
    # above is >=tau E/2 nats. Colour log1p≤sqrt(tau), so positive
    # polynomial certificate requires tau < max(2C/E,(2C/(lE))²).
    if not E:return 63
    z=max(2*C/E,(2*C/(l*E))**2)
    return min(63,floorlog(z)) if z>0 else -64

def scan_effective(base,rows,N,*,deadline=float('inf')):
    st=perf_counter();mf=minfee(base);inv=inv_ln2_upper(N);p=(16*N).bit_length();G=defaultdict(list);data={};minpow=max(-63,1+floorlog(F(4*mf,N)))
    for x in rows:
        c0,c1=map(ep,x['observed']);e0,e1=map(ep,x['expected']);l=int(x['length']);i=int(x['id'])
        if not 0<=c0<=c1 or not 0<=e0<=e1 or l<2 or i<0:raise ValueError('directed aggregate')
        if c0>e1:G[l].append((i,c0,e1));data[i]=(l,c0,e1)
    out={};counts=defaultdict(int);complete=True
    def trial(l,I,C,E,t,method):
        if not I:return
        E=min(E,F(N))
        if C>N:raise ArithmeticError('observed same-length mass capacity')
        R=raw_bound(C,E,l,t,N,inv,p);counts['bounds']+=1;key=l,int(len(I)>1);best=out.get(key)
        if R<=8*mf or best is not None and R-8*mf<=best.paid_lower:return
        X=pack_effective(base,{i:t for i in I},(l,),R,method);counts['actual_wires']+=1
        if X and X.paid_lower>0 and(best is None or X.paid_lower>best.paid_lower):out[key]=X
    def support(l,I,C,E,method):
        # all positive-certificate dyadic rates under actual native width
        # and tiny-rate raw paid upper, not arbitrary t cap.
        E=min(E,F(N))
        for k in range(minpow,max_cert_power(C,E,l)+1):
            if perf_counter()>=deadline:return False
            trial(l,I,C,E,F(2)**k,method)
        return True
    for l,V in sorted(G.items()):
        V.sort(key=lambda x:(-(x[1]-x[2])/x[1],x[0]));I=[];C=E=F(0)
        for i,c,e in V:
            if perf_counter()>=deadline:complete=False;break
            I.append(i);C+=c;E+=e;counts['prefixes']+=1
            if not support(l,I,C,E,'ratio_prefix')or len(I)>1 and not support(l,(i,),c,e,'singleton'):complete=False;break
        if not complete:break
        # Additional exact additive-price support at each actual possible
        # dyadic rate, not only sorted ratio prefixes. Zero-price support
        # also offered because real compressed CP can share record price.
        K=max(max_cert_power(c,e,l)for _,c,e in V)
        for k in range(minpow,K+1):
            if perf_counter()>=deadline:complete=False;break
            t=F(2)**k;a=coeff(l,t,p);R=[];S=[]
            for i,c,e in V:
                x=a*c-t*e*inv
                if x>0:R.append((i,c,e))
                if x>8*(len(put(i))+len(put(t.numerator))):S.append((i,c,e))
            for X,method in((R,'positive_linear'),(S,'actual_record_linear')):
                if X:
                    J,c,e=zip(*X);trial(l,J,sum(c),sum(e),t,method);counts['linear_supports']+=1
        if not complete:break
    # Merge discovered positive length banks by exact mixed aggregate
    # certificate, preserving distinct actual common odds. Greedy
    # proposals only, no exclusion of nonlinear joint source gains.
    M=list(out.values());M.sort(key=lambda x:-x.paid_lower)
    joint=M[0]if M else None
    if joint:
        pending=M[1:]
        while pending and perf_counter()<deadline:
            cur=dict(joint.boosts);best=None;at=None
            for j,Y in enumerate(pending):
                if any(i in cur for i,t in Y.boosts):continue
                V=cur|dict(Y.boosts);A=[(data[i][0],t,data[i][1],data[i][2])for i,t in V.items()];R=mixed_bound(A,N,inv,p)
                X=pack_effective(base,V,[l for l,t,c,e in A],R,'mixed_greedy');counts['mixed_trials']+=1
                if X and X.paid_lower>joint.paid_lower and(best is None or X.paid_lower>best.paid_lower):best=X;at=j
            if best is None:break
            joint=best;pending.pop(at)
        if joint!=M[0]:M.append(joint);M.sort(key=lambda x:-x.paid_lower)
    return M,dict(complete=complete,counts=dict(counts),positive_residual_words=sum(map(len,G.values())),lengths=len(G),time=perf_counter()-st,scope='positive aggregate lower on complete offered ratio/single/linear dyadic supports only if complete; not raw optimum; mixed greedy proposals')

def summary_effective(X,base):
    return dict(lengths=X.lengths,words=len(X.boosts),boost_summary={str(t):sum(u==t for _,u in X.boosts)for _,t in X.boosts},raw_lower_bits=float(X.raw_lower),paid_lower_bits=float(X.paid_lower),fee_bytes=cp_fee(base,X.body),method=X.method)

def actual_main():
    from pathlib import Path
    import json,hashlib,resource,sys
    J=json.loads(Path('phase100_neutral_exposure_result.json').read_text());base=Path('phase96_smoothed_selected.bin').read_bytes()
    if hashlib.sha256(base).hexdigest()!=J['base_sha']:raise ValueError('frozen base identity')
    _,rows=cpread(base);K=sorted(rows,key=lambda c:(len(c),c))
    if any(not 0<=x['id']<len(K)or len(K[x['id']])!=x['length']for x in J['rows']):raise ValueError('context IDs')
    M,S=scan_effective(base,J['rows'],J['stats']['events'],deadline=perf_counter()+float(sys.argv[1]))
    from phase100_neutral_lift import read
    out=[]
    for j,q in enumerate(M):
        cp=b'NCL2'+field(base)+field(q.body);b,ls,d,w=read(cp)
        assert b==base and ls[1]==1 and sum(ls)==1 and len(w)==len(q.boosts)
        name=f'phase100_effective_birth_{j}.bin';Path(name).write_bytes(cp)
        out.append(summary_effective(q,base)|dict(checkpoint=name,sha256=hashlib.sha256(cp).hexdigest()))
    Z=dict(source_sha=J['source_sha'],base_sha=J['base_sha'],solver=S,candidates=out,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path('phase100_effective_birth_result.json').write_text(json.dumps(Z,indent=2));print(json.dumps(Z,indent=2))
if __name__=='__main__':actual_main()
