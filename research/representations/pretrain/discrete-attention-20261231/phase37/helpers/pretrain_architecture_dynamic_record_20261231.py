"""DLC1 dynamic lifetime controller over frozen RF1 finite palettes.
Only old authorized FIT. Full proper raw continuation; no target labels."""
from fractions import Fraction as F
from collections import defaultdict,Counter
from functools import cmp_to_key
import time,math,json,hashlib,resource
from pathlib import Path
import pretrain_native_record_fresh_deploy_20261231 as R
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_key_fit_20261231 as K

RF_SHA='d96a39d307d726ca289961458bc264def2b292f1fa42189b9d9c420c0ea44785'
BASE_SHA='12a7872f09d88ab9637b0a79f22729b85e2f1dbdecdc6ae3480afd6fc8128d1b'
# Opcode=(lifetime,read,weight). No arbitrary age threshold or role name.
OPS=tuple((cycle,op,weight)for cycle in (0,1)for op in ('fresh','alias','all','last_palette','last_role')
          for weight in (0,1)if (not cycle or op in ('fresh','alias'))and (op in ('fresh','alias','all')or weight==0))
DIRECT=tuple(i for i,z in enumerate(OPS)if not z[0])

def palettes(wire):
    head,rows=R.unpack(wire);V={}
    for k,(s,g,q)in rows.items():
        if not q:continue
        a=R.Names(q)
        if a.kind in (1,4):v=tuple(sorted(a.count))
        elif a.kind==3:v=a.words
        else:continue
        V[k]=v
    return V
def vi(n):return R.vi(n)
def row_wire(k,i,j):
    a,b,c=k
    assert 0<=i<len(OPS)and 1<=j<=255 and c in (0,1)
    return vi(a)+vi(b)+bytes([c,i,j])
def pack(base,rows):
    V=palettes(base)
    assert all(k in V for k in rows)
    if not rows:return base
    return b'DLC1'+vi(len(base))+base+vi(len(rows))+b''.join(row_wire(k,i,g)for k,(i,g)in sorted(rows.items()))
def unpack(wire):
    if wire[:4]!=b'DLC1':R.unpack(wire);return wire,{}
    r=R.Read(wire);r.take(4);base=r.take(r.u());D={}
    for _ in range(r.u()):
        k=r.u(),r.u(),r.take(1)[0];i,g=r.take(2)
        if k in D:raise ValueError('duplicate row')
        row_wire(k,i,g);D[k]=i,g
    r.done();assert D and pack(base,D)==wire
    return base,D

class Life:
    """Observed binding update independent of which emission branch emits.
    Track permanent and exhaustion-released scopes; all role occurrences,
    including different offer-availability row, update the namespace."""
    def __init__(self,V,selected=None):
        self.V={k:frozenset(v)for k,v in V.items()if selected is None or k in selected}
        self.roles=defaultdict(list)
        for k in self.V:self.roles[k[:2]].append(k)
        self.e={k:set()for k in self.V};self.p={k:set()for k in self.V}
        self.last={};self.lastv={};self.resets=Counter()
        self.peak=0;self.peak_live=0
    def begin(self,ctx):
        due=[]
        for k in self.roles[ctx]:
            if len(self.e[k])==len(self.V[k]):
                self.e[k].clear();self.resets[k]+=1;due.append(k)
        return tuple(due)
    def finish(self,ctx,w):
        if ctx in self.roles:self.last[ctx]=w
        for k in self.roles[ctx]:
            if w in self.V[k]:
                self.e[k].add(w);self.p[k].add(w);self.lastv[k]=w
        self.peak=max(self.peak,sum(len(w)for w in self.last.values())+sum(len(w)for w in self.lastv.values()))
        self.peak_live=max(self.peak_live,sum(map(len,self.e.values()))+sum(map(len,self.p.values())))
    def subset(self,k,i):
        cycle,op,weight=OPS[i];V=self.V[k];A=self.e[k]if cycle else self.p[k]
        if op=='fresh':return V-A
        if op=='alias':return A
        if op=='all':return V
        if op=='last_palette':w=self.lastv.get(k)
        else:w=self.last.get(k[:2])
        return frozenset()if w is None else frozenset((w,))

class Model:
    """Actual portable DLC1 deployment with frozen RF1 proper raw law."""
    def __init__(self,bg,wire,A=None,wb=None):
        self.base,self.rows=unpack(wire);self.m=R.Model(bg,self.base,A,wb);self.A=self.m.A
        self.L=Life(palettes(self.base),self.rows);self.reset()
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
    def event(self,w,closed):
        A=self.A;q=self.m.event(w,closed)
        if not self.g:return q
        if self.weight:
            z=A.zero
            for v,p in zip(self.S,self.M):
                if (v==w if closed else v.startswith(w)):z=A.add(z,p)
            n=A.div(z,self.Z)
        else:n=A.point(F(sum(v==w if closed else v.startswith(w)for v in self.S),len(self.S)))
        return A.add(A.mul(A.point(1-self.g),q),A.mul(A.point(self.g),n))
    def next_law(self):
        A=self.A;w=self.m.prefix;z=self.event(w,False)
        h=(self.m.B.start+w)[-self.m.B.bg.wb.order:];stop=A.div(self.event(w,True),z);out={}
        for b in range(256):
            if b in self.m.B.bg.S:out[b]=A.mul(stop,A.point(self.m.B.wb.next(h,b)/self.m.B.wb.stop(h)))
            else:out[b]=A.div(self.event(w+bytes([b]),False),z)
        return out
    def observe(self,b):
        if b in self.m.B.bg.S:
            self.L.finish(self.m.B.ctx,self.m.prefix);self.m.observe(b);self.reset()
        else:self.m.observe(b)
    def whole(self,w,closed,delim=None):
        assert not self.m.prefix
        p=self.event(w,closed)
        if closed:
            self.L.finish(self.m.B.ctx,w);self.m.B.finish(w,delim);self.m.reset_onset();self.reset()
        else:self.m.prefix=w
        return p

def fields(g,d):
    a=0
    for t,x in enumerate(d):
        if x in g.S:
            yield d[a:t],True,x;a=t+1
    if a<len(d):yield d[a:],False,None

def preflight(D,g,base,A):
    V=palettes(base);stats={k:Counter()for k in V};data={k:[Counter()for _ in OPS]for k in V}
    wb=R.WBMass(g);total=0;calls=0;resets=Counter();peak=0;peaklive=0
    for d in D:
        m=R.Model(g,base,A,wb);L=Life(V)
        for w,cl,x in fields(g,d):
            assert cl,'frozen source had no censored fields'
            ctx=m.B.ctx;k=m.B.key;due=L.begin(ctx);total+=1
            if k in V:
                z=stats[k];z['events']+=1;z['palette_size']=len(V[k]);z['inside']+=int(w in L.V[k])
                z['repeat_permanent']+=int(w in L.p[k]);z['repeat_active']+=int(w in L.e[k])
                z['permanent_exhausted']+=int(len(L.p[k])==len(V[k]))
                z['reset_now']+=int(k in due);z['post_reset_reused']+=int(w in L.p[k]and w not in L.e[k])
                p=m.event(w,True);calls+=1;M={w:p};cache={}
                for i,op in enumerate(OPS):
                    S=tuple(sorted(L.subset(k,i)))
                    if not S:r=A.one
                    elif w not in S:r=A.zero
                    elif not op[2]:r=A.div(A.point(F(1,len(S))),p)
                    else:
                        if S not in cache:
                            q=A.zero
                            for v in S:
                                if v not in M:M[v]=m.event(v,True);calls+=1
                                q=A.add(q,M[v])
                            cache[S]=q
                        # R(y|S)/R(y) = 1/R(S), exact tied cancellation.
                        r=A.div(A.one,cache[S])
                    data[k][i][r]+=1
            L.finish(ctx,w);m.B.finish(w,x);m.reset_onset()
        resets.update(L.resets);peak=max(peak,L.peak);peaklive=max(peaklive,L.peak_live)
    for k,z in stats.items():z['all_role_resets']=resets[k]
    return data,{k:dict(z)for k,z in stats.items()},dict(fields=total,probability_calls=calls,peak_last_payload=peak,peak_scope_entries=peaklive,
                  WB_prob_cache=len(wb.cache),WB_word_cache=len(wb.wordcache),WB_set_cache=len(wb.setcache))

def endpoint_product(A,xs,up=False):
    z=A.one[0]
    for v in xs:z=X.m_mul(z,v,A.p,up)
    return z
def high(a,b):return a if X.cmp(a,b)>=0 else b
class Gates:
    def __init__(self,A,c):
        self.A=A;self.c=tuple((r,n)for r,n in c.items()if r!=A.one);self.cache={}
    def score(self,j):
        if j not in self.cache:
            A=self.A;v=A.one
            if j:
                p=A.point(F(256-j,256));q=A.point(F(j,256))
                for r,n in self.c:
                    z=A.add(p,A.mul(q,r));v=A.mul(v,A.power(z,n))
            self.cache[j]=v
        return self.cache[j]
    def fit(self):
        A=self.A;l=0;r=255;unknown=False
        while l<r:
            j=(l+r)//2;v=A.compare(self.score(j+1),self.score(j))
            if v is None:unknown=True;break
            if v>0:l=j+1
            else:r=j
        if not unknown:
            z=self.score(l);return l,z,z[1],len(self.cache),True
        # Only an interval-ambiguous comparison triggers exact full finite
        # menu evaluation; no floating gate tuning or missed maximum.
        for j in range(256):self.score(j)
        j=max(range(256),key=cmp_to_key(lambda a,b:X.cmp(self.cache[a][0],self.cache[b][0])))
        u=max((z[1]for z in self.cache.values()),key=cmp_to_key(X.cmp))
        z=self.cache[j];return j,z,u,len(self.cache),A.compare(z,(u,u)) in (0,1)

def fit_all(A,data,base):
    out={};info={};nfit=0;evals=0;exact=0
    for k,D in data.items():
        if not D or not sum(D[0].values()):continue
        Z=[]
        # Collapse OBSERVED equal ratio tapes only if exact structural
        # sequence of factors is same as interval representation. No
        # future-law or exact score equality claim from floating values.
        # We do not discard ambiguous ties: all logical op rows scored.
        for i,c in enumerate(D):
            nfit+=1;g,z,u,n,cert=Gates(A,c).fit();evals+=n;exact+=int(cert)
            fee=len(row_wire(k,i,max(1,g)))
            # Gate0 is OFF. For a nonzero best lower, actual row code.
            paid=A.shift(z,-8*fee)if g else A.one
            hi=X.m_mul(u,(1,-8*fee),A.p,True) # upper for active proposals even if selected j=0
            hi=high(hi,A.one[1])
            Z.append(dict(op=i,gate=g,raw=z,raw_upper=u,paid=paid,upper=hi,fee=fee,certified_gate=cert))
        out[k]=Z
    return out,dict(operations=nfit,gate_evaluations=evals,certified_gates=exact)

def arm(A,base,fit,allowed):
    # Independent row onsets. For each row choose maximal lower actual
    # candidate, and independent optimistic upper of all declared options.
    C=[];U=[]
    for k,rows in fit.items():
        W=[z for z in rows if z['op']in allowed];v=max(W,key=cmp_to_key(lambda a,b:X.cmp(a['paid'][0],b['paid'][0])))
        h=max((z['upper']for z in W),key=cmp_to_key(X.cmp))
        if v['gate'] and X.cmp(v['paid'][0],A.one[0])>0:C.append((k,v))
        if X.cmp(h,A.one[1])>0:U.append(h)
    C.sort(key=cmp_to_key(lambda a,b:-X.cmp(a[1]['paid'][0],b[1]['paid'][0])))
    U.sort(key=cmp_to_key(lambda a,b:-X.cmp(a,b)))
    best=A.one;wire=base;rows={};gross=A.one
    for n in range(1,len(C)+1):
        W={k:(v['op'],v['gate'])for k,v in C[:n]};cp=pack(base,W);z=A.one
        for k,v in C[:n]:z=A.mul(z,v['raw'])
        paid=A.shift(z,-8*(len(cp)-len(base)))
        if X.cmp(paid[0],best[0])>0:best=paid;wire=cp;rows=W;gross=z
    upper=A.one[1]
    for n in range(1,len(U)+1):
        z=endpoint_product(A,U[:n],True);fee=4+len(vi(len(base)))+len(vi(n))
        z=X.m_mul(z,(1,-8*fee),A.p,True);upper=high(upper,z)
    assert unpack(wire)[1]==rows
    assert X.cmp(best[0],upper)<=0
    return dict(wire=wire,rows=rows,raw=gross,paid=best,upper=upper)

def replay(D,g,base,wire,A):
    wb=R.WBMass(g);gain=A.one;events=0;peak=0;peaklive=0
    for d in D:
        M=Model(g,wire,A,wb);B=R.Model(g,base,A,wb)
        for w,cl,x in fields(g,d):
            p=M.whole(w,cl,x);q=B.whole_field(w,cl,x);gain=A.mul(gain,A.div(p,q));events+=1
        peak=max(peak,M.L.peak);peaklive=max(peaklive,M.L.peak_live)
    return gain,dict(fields=events,peak_last_payload=peak,peak_scope_entries=peaklive,WB_prob_cache=len(wb.cache),
                     WB_word_cache=len(wb.wordcache),WB_set_cache=len(wb.setcache))

def report(A,z,base):
    return dict(bytes=len(z['wire']),extra_bytes=len(z['wire'])-len(base),raw_log=A.log(z['raw']),
                paid_log=A.log(z['paid']),certified_optimum_upper_log=A.log((z['upper'],z['upper']))[1],
                raw=z['raw'],paid=z['paid'],upper=z['upper'],
                rows=[dict(key=k,opcode=OPS[i],gate=j)for k,(i,j)in sorted(z['rows'].items())])

def main(path,base):
    assert hashlib.sha256(base).hexdigest()==RF_SHA
    t=time.perf_counter();D,c,O,g,basewire=K.load(Path(path))
    assert hashlib.sha256(basewire).hexdigest()==BASE_SHA
    loadtime=time.perf_counter()-t
    A=X.Arithmetic(X.initial_precision(sum(map(len,D))))
    t=time.perf_counter();data,stats,layout=preflight(D,g,base,A);prep=time.perf_counter()-t
    assert layout['fields']==27989
    t=time.perf_counter();F0,meta=fit_all(A,data,base)
    direct=arm(A,base,F0,DIRECT);dyn=arm(A,base,F0,range(len(OPS)));fit_time=time.perf_counter()-t
    proved=X.cmp(dyn['paid'][0],direct['upper'])>0 and any(OPS[i][0]for i,j in dyn['rows'].values())
    res=dict(FITsha=K.FIT_SHA,RF1sha=RF_SHA,base_sha=BASE_SHA,docs=len(D),raw_bytes=sum(map(len,D)),precision=A.p,
             layout=layout,stats=[dict(key=k,**v)for k,v in sorted(stats.items())],fit=meta,direct=report(A,direct,base),
             dynamic=report(A,dyn,base),proved_paid_dynamic_gain=proved,load_seconds=loadtime,prep_seconds=prep,fit_seconds=fit_time)
    # Only actual certified improvement justifies full portable replay.
    if proved:
        t=time.perf_counter();d,ds=replay(D,g,base,direct['wire'],A);dt=time.perf_counter()-t
        t=time.perf_counter();v,vs=replay(D,g,base,dyn['wire'],A);vt=time.perf_counter()-t
        assert A.compare(d,direct['raw'])is None or A.compare(d,direct['raw'])==0
        assert A.compare(v,dyn['raw'])is None or A.compare(v,dyn['raw'])==0
        p=A.shift(d,-8*(len(direct['wire'])-len(base)));q=A.shift(v,-8*(len(dyn['wire'])-len(base)))
        assert X.cmp(q[0],p[1])>0
        res.update(replay=dict(direct=ds,dynamic=vs,direct_seconds=dt,dynamic_seconds=vt,
                               paid_ratio=A.div(q,p),direct_hex=direct['wire'].hex(),dynamic_hex=dyn['wire'].hex()))
    res['maxrss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(res))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('fit_root');p.add_argument('rf1_hex')
    a=p.parse_args();main(a.fit_root,bytes.fromhex(Path(a.rf1_hex).read_text().strip()))
