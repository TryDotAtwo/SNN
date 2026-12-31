"""Preregistered actual FIT-only one selected event stream. Base CTP1
unchanged. Extra code<=299; total prep+fit wall<=250.03s. No reserve."""
from time import perf_counter
from fractions import Fraction as F
from collections import Counter,defaultdict
from array import array
from math import isqrt,prod,log
from pathlib import Path
import hashlib,json,signal,resource
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_signed_grid_20261231 as G
import pretrain_native_class_instrument_20261231 as H
import pretrain_native_class_wire_20261231 as W
import pretrain_native_class_integer_20261231 as I
import pretrain_native_class_train_20261231 as T
import pretrain_native_class_sparse_20261231 as S
import pretrain_native_class_prefix_base_20261231 as P
import pretrain_native_class_acquire_20261231 as A
import pretrain_native_record_key_exact_20261231 as R
from ctw_mdl import Model,log2int
from ctw_ac import Compiled
from pretrain_native_signed_cone_deploy_20261231 import rat
from pretrain_native_relative_kernel_20261231 import uint
CAP=299;LIMIT=250.03
start=globals().get('runner_start',perf_counter());deadline=start+LIMIT
report=dict(scope='frozen full FIT only, external raw length, one gate stream',cap_extra_bytes=CAP,time_cap=LIMIT)
class End(RuntimeError):pass
def check():
    if perf_counter()>=deadline:raise End('full preparation/fit wall cap')
def alarm(a,b):raise End('full preparation/fit wall alarm')
signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-perf_counter()))
def cmp(f,bits):
    n=sum(f.values());p=max(3,(8*(2*n+1)).bit_length())
    while True:
        check();z=T.product_compare(f,bits,max_precision=p,max_exact_bits=p)
        if z['decision'] is not None:return z
        p*=2
def cross(f,g):
    z=Counter(f)
    for v,n in g.items():z[1/v]+=n
    return z
def logbounds(f):
    n=sum(f.values());p=max(3,(8*(2*n+1)).bit_length());A0=R.Arithmetic(p);z=A0.one
    for v,k in f.items():z=A0.mul(z,A0.power(A0.point(v),k))
    b=max(1,(4*max(1,n)).bit_length());Q=1<<b
    l,u=log2int(z[0][0],b)[0]+z[0][1]*Q,log2int(z[1][0],b)[1]+z[1][1]*Q
    return (float(F(l,Q)),float(F(u,Q)))
def wire_static(p,key,u,v):
    if not u and not v:return b''
    q=0
    for b in key:q=(q<<1)|b
    return b'HCS1'+W.partition(p)+uint(len(key))+q.to_bytes((len(key)+7)//8,'big')+rat(u)+rat(v)
def unpack_static(w):
    from pretrain_native_relative_kernel_20261231 import Reader
    from pretrain_native_signed_cone_deploy_20261231 import read_rat
    r=Reader(w)
    if r.get(4)!=b'HCS1':raise ValueError('static wire')
    p,k=W.unpartition(r,256)
    if k!=2:raise ValueError('binary static grouping')
    n=r.u();v=int.from_bytes(r.get((n+7)//8),'big')
    if v>>n:raise ValueError('static key padding')
    key=tuple(v>>i&1 for i in range(n-1,-1,-1));u,v=read_rat(r),read_rat(r)
    if u<0 or v<0 or u+v>1 or r.i!=len(w) or wire_static(p,key,u,v)!=w:raise ValueError('canonical static')
    return p,key,u,v
def static_factors(group,u,v):
    q=Counter()
    for (a,b),n in group.items():
        f=1-u-v+(u if not a else v)/b
        if not f:return None
        if f!=1:q[f]+=n
    return q
def static_fit(p,key,group,n):
    import numpy as np
    from scipy.optimize import minimize
    X=np.array([[(-1+1/float(q)) if a==0 else -1,(-1+1/float(q)) if a==1 else -1] for a,q in group],dtype=np.float64);c=np.array(list(group.values()),dtype=np.float64)/n
    def fun(z):
        q=1+X@z
        if min(q)<=0:return 1e100,np.zeros(2)
        return -float(c@np.log(q)),-((c/q)@X)
    q=minimize(lambda z:fun(z)[0],np.zeros(2),jac=lambda z:fun(z)[1],bounds=((0,1),(0,1)),constraints=({'type':'ineq','fun':lambda z:1-z.sum(),'jac':lambda z:np.array([-1.,-1.])},),method='SLSQP')
    success=bool(q.success);z=np.clip(q.x,0,1)
    if z.sum()>1:z/=z.sum()
    menu={(F(0),F(0))}
    for p0 in range(n.bit_length()+1):
        m=1<<p0;a,b=(int(x*m) for x in z)
        for i in (a,a+1):
            for j in (b,b+1):
                if i+j<=m:menu.add((F(i,m),F(j,m)))
    best=dict(u=F(0),v=F(0),f=Counter(),wire=b'',approx=tuple(map(float,z)));trials=0
    # Stable order by actual code then numeric proposal distance.
    for u,v in sorted(menu,key=lambda x:(len(wire_static(p,key,*x)),float((x[0]-F(float(z[0])))**2+(x[1]-F(float(z[1])))**2),x)):
        check();w=wire_static(p,key,u,v)
        if len(w)>CAP:continue
        f=static_factors(group,u,v)
        if f is None:continue
        trials+=1
        if cmp(cross(f,best['f']),8*(len(w)-len(best['wire'])))['decision']>0:best=dict(u=u,v=v,f=f,wire=w,approx=tuple(map(float,z)))
    u,v=best['u'],best['v'];
    if best['wire']:assert unpack_static(best['wire'])==(p,key,u,v)
    s=[F(0)]*3
    for (a,q),k in group.items():
        f=1-u-v+(u if not a else v)/q
        s[0]+=k/f;s[1]+=k*(1/q if not a else 0)/f;s[2]+=k*(1/q if a else 0)/f
    upper=max(s)/n
    assert upper>=1
    best.update(trials=trials,raw_gain_bits=logbounds(best['f']),continuous_raw_upper_factor=upper,optimizer_success=success)
    return best
def main():
    check();raw=Path('pg1184_fit.raw').read_bytes();wire=Path('pg1184_ctp.bin').read_bytes()
    assert len(raw)==1382799 and hashlib.sha256(raw).hexdigest()=='342101e20ec452f5ec8d403c8dac274a682a169aba266ec4c7bd9c16fbc13a35'
    assert len(wire)==65135 and hashlib.sha256(wire).hexdigest()=='a273f6a7559182dca7d792e5f86ce60a053cc3da0fd664387d2c6b124de05e25'
    M=Model(wire);AC=Compiled(M);root=M.roots[0];keys={};streams={};Q=[(root,0,0)]
    while Q:
        x,h,d=Q.pop()
        for b,k,L,y in x.children:
            v=h|(k<<d);t=d+L;w=tuple(v>>i&1 for i in range(t-1,-1,-1));keys[id(y)]=w;streams[id(y)]=bytearray();Q.append((y,v,t))
    report.update(source_bytes=len(raw),base_bytes=len(wire),base_sha=hashlib.sha256(wire).hexdigest(),source_sha=hashlib.sha256(raw).hexdigest(),gate_paths=len(keys),base_AC=AC.log)
    h=n=0;mask=(1<<M.maxdepth)-1;states=array('I');app=0;ts=perf_counter()
    for b in raw:
        check();states.append(AC.state);x=root;d=0
        while n>d:
            q=h>>d&1;r=next((z for z in x.children if z[0]==q),None)
            if r is None:break
            _,k,L,y=r
            if n<d+L or ((h>>d)^k)&((1<<L)-1):break
            streams[id(y)].append(b);app+=1;x=y;d+=L
        AC.observe(b);h=((h<<8)|b)&mask;n=min(M.maxdepth+1,n+8)
    report.update(preflight_occurrences=app,base_state_tape_bytes=len(states)*states.itemsize,preflight_scan_seconds=perf_counter()-ts)
    chosen=None;support=0;pos=0;best_proxy=float('-inf');ts=perf_counter()
    for i,v in streams.items():
        check()
        if len(v)<2:continue
        s=A.proxy(v);support+=1
        if s>0:pos+=1
        w=keys[i]
        if chosen is None or (s,-len(w),tuple(-b for b in w))>(best_proxy,-len(keys[chosen]),tuple(-b for b in keys[chosen])):chosen=i;best_proxy=s
    report.update(proxy_supported_paths=support,positive_proxy_paths=pos,best_proxy_nats=None if chosen is None or best_proxy==float('-inf') else best_proxy,proxy_seconds=perf_counter()-ts)
    if chosen is None or best_proxy<=0:report['result']='no positive offered event KT proxy';return
    key=keys[chosen];seq=bytes(streams[chosen]);report.update(gate_key_bits=''.join(map(str,key)),event_count=len(seq),distinct_event_bytes=len(set(seq)))
    del streams
    p,pr=A.partition(seq);report['partition_proposal']=pr
    if p is None:report['result']='no nondegenerate data-derived grouping';return
    y=bytes(p[b] for b in seq);n=len(y);group=Counter();mask0=sum(1<<i for i,a in enumerate(p) if not a);mask1=((1<<256)-1)^mask0
    ix=S.BitOccurrences((raw,),(key,));positions=ix.union((key,),0)
    assert bytes(raw[i] for i in positions)==seq
    plan=P.Cover(mask0,8);cache={};qobs=[];ts=perf_counter()
    for i,a in zip(positions,y):
        check();s=states[i]
        if s not in cache:
            AC.restore((s,0));cache[s]=1-AC.mask_mass(mask1) if plan.complement else AC.mask_mass(mask0)
        q=cache[s] if not a else 1-cache[s]
        assert 0<q<=1;qobs.append(q);group[a,q]+=1
    report.update(base_class_queries=len(cache),distinct_class_rows=len(group),base_mask_plan=plan.report(),base_class_seconds=perf_counter()-ts,
        partition_hex=W.partition(p).hex(),partition_sha=hashlib.sha256(bytes(p)).hexdigest(),occurrence_index=ix.report())
    del states
    static=static_fit(p,key,group,n);lo,hi=static['raw_gain_bits'];report['static']=dict(u=static['u'],v=static['v'],wire_bytes=len(static['wire']),wire_hex=static['wire'].hex(),
        raw_gain_bits=(lo,hi),paid_gain_bits=(lo-8*len(static['wire']),hi-8*len(static['wire'])),trials=static['trials'],
        continuous_upper=static['continuous_raw_upper_factor'],continuous_raw_gain_upper_bits=logbounds(Counter(static['f'])+Counter({static['continuous_raw_upper_factor']:n}))[1])
    check();maxdim=isqrt(CAP//2);emp=A.empirical(y,maxdim)
    if emp is None:report['result']='no rank>=3 empirical signed proposal';return
    report['empirical']=dict(depth=emp['depth'],rank=emp['rank'],rows=emp['empirical_rows'],probes=emp['probes'],scale=emp['scale'],windows=emp['windows'],maxdim=maxdim)
    cone=emp['cone'];bank=H.Atoms(cone,max_checks=3);marg=(F(y.count(0),n),F(y.count(1),n));proposals=[];seen=set()
    # Coarsest->finest observed empirical resolution, exact actual code.
    for b in range(n.bit_length()+1):
        check();K=A.quantize(emp['K'],b);beta=F(1)
        try:
            m=tuple(((bank.add(T0),F(1)),) if any(v for r in T0 for v in r) else () for T0 in K)
        except C.Limit:
            K,beta=A.attenuation(K,cone,marg);m=tuple(((bank.add(T0),F(1)),) for T0 in K)
        h=H.Head(bank,tuple(range(256)),p,m,alpha=emp['alpha'],gate=H.BitGate(F(0),((key,F(1)),)),delta=F(2)**(-b))
        w=W.pack(h)
        if len(w)>CAP or w in seen:continue
        seen.add(w);err=sum((u-v)**2 for X,Y in zip(K,emp['K']) for a,c in zip(X,Y) for u,v in zip(a,c))
        proposals.append((err,len(w),b,beta,h))
    report.update(signed_operator_offers=len(proposals),atom_preparation=bank.seconds)
    if not proposals:report['result']='no certified signed proposal under actual code cap';return
    # Proposal priority only: increasingly accurate empirical moment
    # approximation, then actual wire; no claim unseen menu eliminated.
    proposals.sort(key=lambda z:z[:3])
    best=dict(f=Counter(),wire=b'',kind='OFF');tested=pruned=0;offers=0;log0=[]
    if static['wire']:
        basebest=dict(f=static['f'],wire=static['wire'])
    else:basebest=dict(f=Counter(),wire=b'')
    report['signed_progress']=dict(tested=0,pruned=0)
    for err,sz,b,beta,h0 in proposals:
        check();gg=[]
        if static['u']+static['v']>0:gg.append(static['u']+static['v'])
        # Finite meaningful precision gate menu: power-of-two scales
        # down to observed count resolution. Certified actual upper
        # used for every candidate; no global optimum claim.
        gg+= [F(2)**(-k) for k in range(n.bit_length()+1)]
        for g in tuple(dict.fromkeys(gg)):
            check();h=h0.edit(gate=H.BitGate(F(0),((key,g),)));w=W.pack(h);offers+=1
            if len(w)>CAP:continue
            ub=tuple(h.mass_bounds(a)[1] for a in range(2));U=Counter()
            for (a,q),k in group.items():U[(1-g)+g*ub[a]/q]+=k
            # Only actual strict code gain vs strongest current
            # known signed/static comparator justifies full replay.
            inc=best
            if cmp(cross(basebest['f'],inc['f']),8*(len(basebest['wire'])-len(inc['wire'])))['decision']>0:inc=basebest
            if cmp(cross(U,inc['f']),8*(len(w)-len(inc['wire'])))['decision']<=0:pruned+=1;continue
            E=I.Engine(h);s=h.state0;F0=Counter();zero=False
            for a,q in zip(y,qobs):
                check();v,s=E.step(s,a,q,g)
                if not v:zero=True;break
                if v!=q:F0[v/q]+=1
            tested+=1
            if zero:continue
            if cmp(cross(F0,best['f']),8*(len(w)-len(best['wire'])))['decision']>0:
                assert W.pack(W.unpack(w))==w
                best=dict(f=F0,wire=w,b=b,beta=beta,g=g,kind='signed',grid_bits=h.geometry.bits,engine=E.report())
                lo,hi=logbounds(F0);report['best_signed']=dict(raw_gain_bits=(lo,hi),paid_gain_bits=(lo-8*len(w),hi-8*len(w)),wire_bytes=len(w),
                    wire_hex=w.hex(),wire_sha=hashlib.sha256(w).hexdigest(),precision=b,attenuation=beta,gate=g,grid_bits=h.geometry.bits,engine=E.report())
            report['signed_progress']=dict(tested=tested,pruned=pruned,offers=offers)
    report['signed_progress']=dict(tested=tested,pruned=pruned,offers=offers,menu_complete=True)
    if best['kind']=='OFF':report['result']='no known strict signed code-paid gain in offered menu (some pruned by stronger static benchmark)';return
    z=cmp(cross(best['f'],basebest['f']),8*(len(best['wire'])-len(basebest['wire'])))
    report['signed_vs_static_paid_decision']=z;report['result']='signed candidate strict paid advantage over actual static witness' if z['decision']>0 else 'signed loses actual static witness'

try:
    main()
except End as e:
    report['result']='budget stop: '+str(e);report['menu_complete']=False
finally:
    signal.setitimer(signal.ITIMER_REAL,0)
    report['seconds']=perf_counter()-start;report['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    def js(x):
        if isinstance(x,F):
            if max(x.numerator.bit_length(),x.denominator.bit_length())>256:return dict(n_hex=format(x.numerator,'x'),d_hex=format(x.denominator,'x'))
            return str(x)
        if isinstance(x,dict):return {str(k):js(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return [js(v) for v in x]
        return x
    print(json.dumps(js(report)),flush=True)
