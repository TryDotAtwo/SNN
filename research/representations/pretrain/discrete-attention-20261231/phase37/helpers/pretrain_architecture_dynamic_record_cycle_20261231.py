"""One decisive stronger no-refit comparator: prior complete-cycle rank replay.
Existing DLC1 op indices unchanged; append one causal point source.
Only approved reused FIT. No model/role/gate changes to frozen dynamic arm."""
from fractions import Fraction as F
from collections import Counter
from functools import cmp_to_key
from pathlib import Path
import time,math,json,hashlib,resource
import pretrain_architecture_dynamic_record_20261231 as D
import pretrain_native_record_fresh_deploy_20261231 as R
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_key_fit_20261231 as K
OP=len(D.OPS);OPS=D.OPS+((0,'prior_cycle',0),)

def row_wire(k,i,j):
    a,b,c=k
    assert 0<=i<len(OPS)and 1<=j<=255 and c in (0,1)
    return D.vi(a)+D.vi(b)+bytes([c,i,j])
def pack(base,rows):
    assert all(k in D.palettes(base)for k in rows)
    if not rows:return base
    return b'DLC1'+D.vi(len(base))+base+D.vi(len(rows))+b''.join(row_wire(k,i,j)for k,(i,j)in sorted(rows.items()))
def unpack(w):
    if w[:4]!=b'DLC1':R.unpack(w);return w,{}
    r=R.Read(w);r.take(4);b=r.take(r.u());A={}
    for _ in range(r.u()):
        k=r.u(),r.u(),r.take(1)[0];i,j=r.take(2)
        assert k not in A;row_wire(k,i,j);A[k]=i,j
    r.done();assert pack(b,A)==w;return b,A

class Life(D.Life):
    def __init__(self,V,selected=None):
        super().__init__(V,selected)
        self.order={k:[]for k in self.V if selected is None or selected[k][0]==OP}
        self.previous={};self.peak_order_entries=0
    def begin(self,ctx):
        for k in self.roles[ctx]:
            if k in self.order and len(self.e[k])==len(self.V[k]):
                v=tuple(self.order[k]);assert len(v)==len(self.V[k])and set(v)==self.V[k]
                self.previous[k]=v;self.order[k].clear()
        return super().begin(ctx)
    def finish(self,ctx,w):
        for k in self.roles[ctx]:
            if k in self.order and w in self.V[k]and w not in self.e[k]:self.order[k].append(w)
        super().finish(ctx,w)
        self.peak_order_entries=max(self.peak_order_entries,sum(map(len,self.order.values()))+sum(map(len,self.previous.values())))
    def subset(self,k,i):
        if i!=OP:return super().subset(k,i)
        if k not in self.previous:return frozenset()
        t=len(self.e[k]);assert t<len(self.previous[k])
        return frozenset((self.previous[k][t],))

class Model(D.Model):
    def __init__(self,g,wire,A=None,wb=None):
        self.base,self.rows=unpack(wire);self.m=R.Model(g,self.base,A,wb);self.A=self.m.A
        self.L=Life(D.palettes(self.base),self.rows);self.reset()
    def reset(self):
        self.L.begin(self.m.B.ctx);z=self.rows.get(self.m.B.key)
        self.g=F(0);self.S=();self.weight=0;self.Z=None
        if z:
            i,j=z;self.S=tuple(sorted(self.L.subset(self.m.B.key,i)));self.weight=OPS[i][2]
            if self.S:
                self.g=F(j,256)
                if self.weight:
                    A=self.A;self.Z=A.zero;self.M=[]
                    for v in self.S:
                        p=self.m.event(v,True);self.M.append(p);self.Z=A.add(self.Z,p)

def collect(Docs,g,base,old,A):
    V=D.palettes(base);C={k:Counter()for k in V};B={k:Counter()for k in old};stats={k:Counter()for k in V}
    wb=R.WBMass(g);total=0;calls=0;lastpeak=0;scopepeak=0;orderpeak=0
    for d in Docs:
        m=R.Model(g,base,A,wb);L=Life(V)
        for w,cl,x in D.fields(g,d):
            assert cl
            ctx=m.B.ctx;k=m.B.key;L.begin(ctx);total+=1
            if k in V:
                z=stats[k];z['events']+=1;S=L.subset(k,OP)
                z['available']+=int(bool(S));z['hit']+=int(w in S)
                p=None
                if w in S:p=m.event(w,True);calls+=1
                r=A.one if not S else A.zero if w not in S else A.div(A.one,p)
                C[k][r]+=1
                if k in old:
                    i,j=old[k];S=L.subset(k,i)
                    if not S:r=A.one
                    elif w not in S:r=A.zero
                    elif not OPS[i][2]:
                        if p is None:p=m.event(w,True);calls+=1
                        r=A.div(A.point(F(1,len(S))),p)
                    else:
                        q=A.zero
                        for v in S:
                            if v==w and p is not None:q=A.add(q,p)
                            else:q=A.add(q,m.event(v,True));calls+=1
                        r=A.div(A.one,q)
                    B[k][r]+=1
            L.finish(ctx,w);m.B.finish(w,x);m.reset_onset()
        lastpeak=max(lastpeak,L.peak);scopepeak=max(scopepeak,L.peak_live);orderpeak=max(orderpeak,L.peak_order_entries)
    return C,B,{k:dict(z)for k,z in stats.items()},dict(fields=total,probability_calls=calls,peak_last_payload=lastpeak,
                  peak_scope_entries=scopepeak,peak_order_entries=orderpeak,WB_prob_cache=len(wb.cache),WB_word_cache=len(wb.wordcache),
                  WB_set_cache=len(wb.setcache))

def stronger(A,base,C,B,old,prior):
    # New positional source gate only; old selected rows are FIXED. The old
    # global optimum upper gives a certified residual upper for all unselected
    # old possibilities, so no need to refit the previous 60-gate menu.
    rows={};lo=[];u=[];oldlower=[];evals=0;certs=0;detail=[]
    for k,c in C.items():
        if not sum(c.values()):continue
        G=D.Gates(A,c);j,z,h,n,cert=G.fit();evals+=n;certs+=int(cert)
        fee=len(row_wire(k,OP,max(1,j)))
        q=A.shift(z,-8*fee)if j else A.one
        v=D.high(X.m_mul(h,(1,-8*fee),A.p,True),A.one[1])
        if k in old:
            i,j0=old[k];z0=D.Gates(A,B[k]).score(j0);evals+=1
            assert len(row_wire(k,i,j0))==fee
            q0=A.shift(z0,-8*fee);a0=D.high(q0[0],A.one[0])
        else:i=j0=0;z0=A.one;q0=A.one;a0=A.one[0]
        oldlower.append(a0);u.append(D.high(a0,v))
        W=[(q,z,OP,j),(q0,z0,i,j0)]
        q1,z1,i1,j1=max(W,key=cmp_to_key(lambda x,y:X.cmp(x[0][0],y[0][0])))
        if j1 and X.cmp(q1[0],A.one[0])>0:lo.append((k,q1,z1,i1,j1))
        detail.append(dict(key=k,gate=j,raw_log=A.log(z),paid_log=A.log(q),certified=cert,upper=v))
    # Sites independent and <=127: any nonempty union has same shared header.
    assert len(C)<128
    H=4+len(D.vi(len(base)))+1
    oldU=tuple(prior['direct']['upper'])
    # Product of all rowwise old optima <= header-scaled old global upper.
    aU=X.m_mul(oldU,(1,8*H),A.p,True)
    fixedL=D.endpoint_product(A,oldlower,False)
    residual=X.m_div(aU,fixedL,A.p,True)
    # max(a_i,b_i) <= (a_i/a_i^L) max(a_i^L,b_i); product and common header.
    ub=X.m_mul(X.m_mul(residual,D.endpoint_product(A,u,True),A.p,True),(1,-8*H),A.p,True)
    ub=D.high(ub,A.one[1])
    rows={k:(i,j)for k,q,z,i,j in lo};wire=pack(base,rows);raw=A.one
    for k,q,z,i,j in lo:raw=A.mul(raw,z)
    paid=A.shift(raw,-8*(len(wire)-len(base)))
    if X.cmp(paid[0],A.one[0])<=0:wire=base;rows={};raw=paid=A.one
    assert X.cmp(paid[0],ub)<=0 and unpack(wire)[1]==rows
    return dict(wire=wire,rows=rows,paid=paid,raw=raw,upper=ub,old_residual=residual,
                gates=detail,gate_evaluations=evals,certified_new_gates=certs)

def replay(Docs,g,base,wire,A):
    wb=R.WBMass(g);gain=A.one;events=0;peak=scope=order=0
    for d in Docs:
        M=Model(g,wire,A,wb);B=R.Model(g,base,A,wb)
        for w,cl,x in D.fields(g,d):
            p=M.whole(w,cl,x);q=B.whole_field(w,cl,x);gain=A.mul(gain,A.div(p,q));events+=1
        peak=max(peak,M.L.peak);scope=max(scope,M.L.peak_live);order=max(order,M.L.peak_order_entries)
    return gain,dict(fields=events,peak_last_payload=peak,peak_scope_entries=scope,peak_order_entries=order,
                     WB_prob_cache=len(wb.cache),WB_word_cache=len(wb.wordcache),WB_set_cache=len(wb.setcache))

def byte_controls(Docs,g,wire):
    """Causally select first available selected site AFTER a scope release for
    cyclic programs; exact Fraction mass/per-byte law, not target selection."""
    base,rows=unpack(wire);tested=set();events=0;laws=0;bits=0;wb=R.WBMass(g);log=[]
    for d in Docs:
        M=Model(g,wire,R.ExactArithmetic(),wb)
        for w,cl,x in D.fields(g,d):
            assert cl
            k=M.m.B.key;z=rows.get(k);cycle=(z and (OPS[z[0]][0] or z[0]==OP))
            eligible=z and k not in tested and M.g and (not cycle or M.L.resets[k]>0)
            if eligible:
                p=M.event(w,True);h=(M.m.B.start+w)[-g.wb.order:]
                expect=p*M.m.B.wb.next(h,x)/M.m.B.wb.stop(h);a=F(1)
                n=0
                for b in w+bytes([x]):
                    q=M.next_law()
                    assert len(q)==256 and all(v>=0 for v in q.values())and sum(q.values(),F(0))==1
                    a*=q[b];laws+=1;n+=1
                    bits=max(bits,max((max(v.numerator.bit_length(),v.denominator.bit_length())for v in q.values()),default=0))
                    M.observe(b)
                assert a==expect;tested.add(k);events+=1;log.append(dict(key=k,op=OPS[z[0]],byte_laws=n))
                if tested==set(rows):return dict(fields_tested=events,byte_laws=laws,max_fraction_bits=bits,sites=log)
            else:
                M.L.finish(M.m.B.ctx,w);M.m.B.finish(w,x);M.m.reset_onset();M.reset()
    assert tested==set(rows),'selected site had no causal exact control'
    return dict(fields_tested=events,byte_laws=laws,max_fraction_bits=bits,sites=log)

def main(path,base,old_result):
    assert hashlib.sha256(base).hexdigest()==D.RF_SHA
    t=time.perf_counter();Docs,c,O,g,basewire=K.load(Path(path));lt=time.perf_counter()-t
    assert hashlib.sha256(basewire).hexdigest()==D.BASE_SHA
    oldcp=bytes.fromhex(old_result['replay']['direct_hex']);dyncp=bytes.fromhex(old_result['replay']['dynamic_hex'])
    assert unpack(oldcp)[0]==unpack(dyncp)[0]==base
    old=unpack(oldcp)[1];A=X.Arithmetic(X.initial_precision(sum(map(len,Docs))))
    t=time.perf_counter();C,B,stats,layout=collect(Docs,g,base,old,A);prep=time.perf_counter()-t
    assert layout['fields']==27989
    t=time.perf_counter();z=stronger(A,base,C,B,old,old_result);ft=time.perf_counter()-t
    # No dynamic refit. Compare strongest new feasible direct to frozen dynamic
    # upper, or frozen dynamic lower to complete optimistic direct-union upper.
    dl,du=map(tuple,old_result['dynamic']['paid'])
    verdict='direct-dominates'if X.cmp(z['paid'][0],du)>0 else 'dynamic-still-wins'if X.cmp(dl,z['upper'])>0 else 'unresolved-or-tied'
    t=time.perf_counter();v,meta=replay(Docs,g,base,z['wire'],A);rt=time.perf_counter()-t
    assert A.compare(v,z['raw'])in (None,0)
    paid=A.shift(v,-8*(len(z['wire'])-len(base)))
    if verdict=='direct-dominates':assert X.cmp(paid[0],du)>0
    if verdict=='dynamic-still-wins':assert X.cmp(dl,z['upper'])>0
    t=time.perf_counter();cc=byte_controls(Docs,g,z['wire']);ct=time.perf_counter()-t
    t=time.perf_counter();dd=byte_controls(Docs,g,dyncp);dt=time.perf_counter()-t
    res=dict(FITsha=K.FIT_SHA,RF1sha=D.RF_SHA,base_sha=D.BASE_SHA,raw_bytes=sum(map(len,Docs)),docs=len(Docs),
             layout=layout,stats=[dict(key=k,**v)for k,v in sorted(stats.items())],new_gates=z['gates'],
             gate_evaluations=z['gate_evaluations'],certified_new_gates=z['certified_new_gates'],
             old_direct_uncertainty=z['old_residual'],strong_direct=dict(bytes=len(z['wire']),hex=z['wire'].hex(),raw_log=A.log(z['raw']),
             paid_log=A.log(z['paid']),upper_log=A.log((z['upper'],z['upper']))[1],paid=z['paid'],upper=z['upper'],
             rows=[dict(key=k,opcode=OPS[i],gate=j)for k,(i,j)in sorted(z['rows'].items())]),
             frozen_dynamic_paid=old_result['dynamic']['paid_log'],verdict=verdict,replay=meta,
             replay_paid=A.log(paid),direct_byte_controls=cc,dynamic_byte_controls=dd,
             load_seconds=lt,prep_seconds=prep,fit_seconds=ft,replay_seconds=rt,direct_byte_seconds=ct,dynamic_byte_seconds=dt,
             maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(res))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('fit_root');p.add_argument('rf1_hex');p.add_argument('initial_result')
    a=p.parse_args();main(a.fit_root,bytes.fromhex(Path(a.rf1_hex).read_text().strip()),json.loads(Path(a.initial_result).read_text()))
