"""Raw general terminal-state native primitive acquisition, no Decimal API.
Causal source suffix key+arbitrary operand strings+learned punctuation boundary.
Read aligned columns into finite discrete state, then deterministic raw token atom
or abstain. Leading horizontal whitespace and terminal delimiter use exact base
conditional law (no output-length oracle). Sparse transition code, arbitrary arity.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
import hashlib,math,time,json,re,gzip,base64,itertools
import numpy as np
import pretrain_native_dectest_screen_20261231 as S
from gsm_raw_arithmetic import basefit,uv,field
H=b' \t';W=b' \t\r\n\f\v';V=b'\r\n\f\v';PAD=256
GATES=np.arange(1,256,dtype=np.float64)/256
LOGA=np.log1p(-GATES);LOGB=np.log(GATES);LN2=math.log(2)

@dataclass(frozen=True)
class Event:
    doc:int;start:int;end:int;target:bytes;kind:str;ratio:F;context:tuple

class ExactBase:
    def __init__(self,B,order=4):self.B=B;self.order=order;self.cache={}
    def row(self,d,p,y):
        k=min(self.order,p);h=0
        for a in d[p-k:p]:h=(h<<8)|a
        q=(k,h,y)
        if q in self.cache:return self.cache[q]
        n,z,c=self.B[(0,0)];a=F(2*c.get(y,0)+1,2*n+256)
        for j in range(1,k+1):
            z0=self.B.get((j,h&((1<<(8*j))-1)))
            if z0:
                n,z,c=z0;a=(c.get(y,0)+z*a)/(n+z)
        self.cache[q]=a;return a
    def ratio(self,d,start,end,z,kind):
        # start at raw invocation after first consumed horizontal separator.
        # skip additional H; their base probabilities cancel in native/base.
        p=start
        while p<end and d[p] in H:p+=1
        if kind=='leadprefix':return F(1)
        stop=1-sum(self.row(d,p,y) for y in H)
        q=F(1)
        for i in range(p,p+len(z)):q*=self.row(d,i,d[i])
        if kind=='whole':
            m=V if not z else W
            q*=sum(self.row(d,p+len(z),y) for y in m)
        assert q>0
        return stop/q

def dataset(D,bound,B):
    E=[];groups=defaultdict(list);base=ExactBase(B);n=0
    for di,d in enumerate(D):
        off=0;ctx={}
        for line in d.splitlines(keepends=True):
            T=list(S.TOK.finditer(line));X=[m.group() for m in T]
            if len(X)==2 and X[0].endswith(b':'):ctx[X[0]]=X[1]
            for j,m in enumerate(T):
                if m.group()!=bound or j<2 or m.end()>=len(line) or line[m.end()] not in H:continue
                a=m.end()+1;p=a
                while p<len(line) and line[p] in H:p+=1
                q=p
                while q<len(line) and line[q] not in W:q+=1
                if q<len(line):kind='whole';e=q+1
                elif p==len(line):kind='leadprefix';e=q
                else:kind='prefix';e=q
                z=line[p:q];r=base.ratio(d,off+a,off+e,z,kind)
                ident=len(E);E.append(Event(di,off+a,off+e,z,kind,r,tuple(sorted(ctx.items()))))
                for i in range(j-1):
                    key=(bound,X[i],j-i-1,line[m.end()])
                    groups[key].append((ident,tuple(X[i+1:j])))
            off+=len(line)
        assert off==len(d)
    return E,groups,dict(base_cache=len(base.cache),activations=len(E))

def cols(args,o):
    k=len(args);L=max(map(len,args),default=0);A=[]
    for i,a in enumerate(args):
        a=a[::-1] if o&(1<<i) else a;p=(PAD,)*(L-len(a))
        A.append(p+tuple(a) if o&(1<<(k+i)) else tuple(a)+p)
    return tuple(zip(*A))

def modewire(m):
    if m is None:return b'\0'
    y,g=m;assert 0<g<256 and all(a not in W for a in y)
    return b'\1'+bytes([g])+field(y)

def topologywire(key,o,K,T):
    b,k,a,s,*pos=key;out=(b'NVT2'+uv(pos[0]) if pos else b'NVT1')+field(b)+field(k)+uv(a)+bytes([s])+uv(o)+uv(K)+uv(len(T))
    for (p,u),j in sorted(T.items()):
        assert len(u)==a and j!=p
        out+=uv(p)+b''.join(uv(x) for x in u)+uv(j)
    return out

def wire(key,o,K,T,modes):
    assert len(modes)==K
    return topologywire(key,o,K,T)+b''.join(modewire(m) for m in modes)

def logfrac(r):return math.log(r.numerator)-math.log(r.denominator)
def match(e,y):
    return e.kind=='leadprefix' or (y==e.target if e.kind=='whole' else y.startswith(e.target))

class Local:
    def __init__(self,key,obs,E):
        self.key=key;self.event=[E[i] for i,x in obs];self.args=[x for i,x in obs];self.n=len(obs)
        self.logs=np.array([logfrac(x.ratio) for x in self.event])
        self.BON=np.logaddexp(LOGA[None,:],LOGB[None,:]+self.logs[:,None])-LOGA[None,:]
        self.y=sorted({e.target for e in self.event if e.kind=='whole'})
        self.ids={y:i for i,y in enumerate(self.y)}
        self.labels=np.array([self.ids.get(e.target,-1) for e in self.event],dtype=np.int32)
        self.match=[np.array([i for i,e in enumerate(self.event) if match(e,y)],dtype=np.int32) for y in self.y]
        self.optw=np.maximum(0.,self.logs)
        self.mcost=np.array([len(modewire((y,1)))*8*LN2 for y in self.y])
        self.abstain_cost=8*LN2
        self.all=np.arange(self.n,dtype=np.int32)
    def fitmode(self,idx):
        # Actual raw objective for one deterministic output token and gate byte.
        # Proposal numeric logs; final exact ratio certificate independently.
        n=len(idx)
        if not n:return None,0.,-self.abstain_cost
        active=np.zeros(self.n,dtype=bool);active[idx]=True
        best=(None,0.,-self.abstain_cost)
        for j,y in enumerate(self.y):
            z=self.match[j];z=z[active[z]]
            if not len(z):continue
            ub=float(self.optw[z].sum())-self.mcost[j]
            if ub<=best[2]:continue
            l=n*LOGA+self.BON[z].sum(axis=0);g=int(np.argmax(l))+1;v=float(l[g-1]);net=v-self.mcost[j]
            if net>best[2]:best=((y,g),v,net)
        return best
    def optimistic(self,idx):
        # Safe gate/miss-free upper for complete target rows in screen.
        # General prefix case requires matching sets; actual TRAIN all complete.
        if any(e.kind!='whole' for e in self.event):
            return max([-self.abstain_cost]+[float(self.optw[z[np.isin(z,idx)]].sum())-c for z,c in zip(self.match,self.mcost)])
        z=np.bincount(self.labels[idx],weights=self.optw[idx],minlength=len(self.y))
        return max(-self.abstain_cost,float(np.max(z-self.mcost)) if len(z) else -self.abstain_cost)
    def assigns(self,o,K,T):
        q=[cols(a,o) for a in self.args];return np.array([self.state(x,T) for x in q],dtype=np.int32)
    @staticmethod
    def state(seq,T):
        s=0
        for u in seq:s=T.get((s,u),s)
        return s
    def fitassign(self,o,K,T,states):
        modes=[];raw=0.
        for s in range(K):
            m,g,p=self.fitmode(np.flatnonzero(states==s));modes.append(m);raw+=g
        w=wire(self.key,o,K,T,modes)
        return dict(o=o,K=K,T=dict(T),modes=tuple(modes),raw=raw,net=raw-len(w)*8*LN2,wire=w,states=states)
    def score(self,model,states=None):
        if states is None:states=self.assigns(model['o'],model['K'],model['T'])
        z=[]
        for i,s in enumerate(states):
            m=model['modes'][s];e=self.event[i]
            if m is None:z.append(F(1));continue
            y,g=m;a=F(g,256);z.append(1-a+a*(e.ratio if match(e,y) else 0))
        return z
    def presplits(self,o,inc=None):
        # State birth via one observed column latch; all candidates in
        # this orientation screened by optimistic gain, exact actual gate fit.
        K=2;Q=[set(cols(a,o)) for a in self.args];I=defaultdict(list)
        for i,R in enumerate(Q):
            for u in R:I[u].append(i)
        base=self.fitassign(o,1,{},np.zeros(self.n,dtype=np.int32))
        best=inc or base;upper=[]
        for u,ii in I.items():
            if len(ii)==self.n:continue
            A=np.array(ii,dtype=np.int32);mask=np.ones(self.n,dtype=bool);mask[A]=False;B=self.all[mask]
            T={(0,u):1};ub=self.optimistic(A)+self.optimistic(B)-len(topologywire(self.key,o,2,T))*8*LN2
            upper.append((ub,u,A,B))
        upper.sort(key=lambda x:(-x[0],x[1]))
        tested=0
        for ub,u,A,B in upper:
            if ub<=best['net']:break
            st=np.zeros(self.n,dtype=np.int32);st[A]=1
            z=self.fitassign(o,2,{(0,u):1},st);tested+=1
            if z['net']>best['net']:best=z
        return best,base,dict(symbols=len(I),split_candidates=len(upper),tested=tested,upper=upper[0][0] if upper else None)
def printable(model):
    return dict(o=model['o'],K=model['K'],transitions=[(s,list(u),d) for (s,u),d in sorted(model['T'].items())],
                modes=[None if m is None else (m[0].hex(),m[1]) for m in model['modes']],raw=model['raw'],net=model['net'],
                bytes=len(model['wire']),sha=hashlib.sha256(model['wire']).hexdigest())
def nonoverlap(obs,E):
    by=defaultdict(list)
    for i,x in obs:
        e=E[i];by[e.doc].append((e.start,e.end))
    return all(all(b<=c for (a,b),(c,d) in zip(sorted(R),sorted(R)[1:])) for R in by.values())

def screen(D,E,groups):
    """One canonical alignment across all raw source suffix groups,
    select by actual gain over strongest fitted K1 constant; proposal
    screen not global orientation optimum. Actual incumbent code charged."""
    out=[];best=None;rs=Counter();t=time.perf_counter()
    for key,obs in groups.items():
        if len({x for i,x in obs})<2 or len({E[i].target for i,x in obs if E[i].kind=='whole'})<2:continue
        if not nonoverlap(obs,E):rs['overlap']+=1;continue
        # Two reusable observed result spellings each associated to
        # >=2 distinct inputs is explicit proposal support.
        H=defaultdict(set)
        for i,x in obs:
            if E[i].kind=='whole':H[E[i].target].add(x)
        if sum(len(v)>=2 for v in H.values())<2:rs['no_two_reusable_outputs']+=1;continue
        if sum(max(0.,logfrac(E[i].ratio)) for i,x in obs)<=len(topologywire(key,0,2,{}))*8*LN2:rs['optimistic_code']+=1;continue
        L=Local(key,obs,E);z,b,d=L.presplits(0);rs['evaluated']+=1
        improvement=z['net']-max(0.,b['net']);out.append(dict(key=[key[0].hex(),key[1].hex(),key[2],key[3],*key[4:]],events=L.n,
            distinct_inputs=len({x for i,x in obs}),outputs=len(L.y),best=printable(z),constant=printable(b),improvement=improvement,screen=d))
        if z['K']>1 and improvement>0 and (best is None or improvement>best[0]):best=(improvement,key,z,b)
    out.sort(key=lambda q:-q['improvement'])
    return best,dict(counters=dict(rs),groups=len(out),leading=out,wall_s=time.perf_counter()-t)

def role_groups(D,E,bound):
    # Pure causal-input evidence for key slot; no target field used.
    role=defaultdict(lambda:defaultdict(list));ident=0
    for d in D:
        for line in d.splitlines(keepends=True):
            T=list(S.TOK.finditer(line));X=[m.group() for m in T]
            for j,m in enumerate(T):
                if m.group()!=bound or j<2 or m.end()>=len(line) or line[m.end()] not in H:continue
                for i in range(j-1):role[i][bound,X[i],j-i-1,line[m.end()],i].append((ident,tuple(X[i+1:j])))
                ident+=1
    assert ident==len(E)
    counts=[(i,sum(len(a) for a in R.values() if len({x for j,x in a})>=2),len(R),
             sum(len({x for j,x in a})>=2 for a in R.values())) for i,R in role.items()]
    i=min(counts,key=lambda x:(-x[1],x[0]))[0]
    return role[i],dict(selected_role=i,coverage=sorted(counts,key=lambda x:(-x[1],x[0])))

def exact_better(L,new,old=None):
    A=L.score(new);B=([F(1)]*L.n if old is None else L.score(old))
    C=Counter(a/b for a,b in zip(A,B) if a!=b)
    num=math.prod(r.numerator**n for r,n in C.items());den=math.prod(r.denominator**n for r,n in C.items())
    bits=8*(len(new['wire'])-(0 if old is None else len(old['wire'])))
    yes=num>(den<<bits) if bits>=0 else (num<<(-bits))>den
    return yes,dict(code_delta_bits=bits,exact_ratio_num_bits=num.bit_length(),exact_ratio_den_bits=den.bit_length(),
        exact_log_net_diagnostic=math.log(num)-math.log(den)-bits*LN2)

def orientation_birth(L,inc):
    # Global reversal swaps each reverse+pad bit: column sequence reversed,
    # identical presence-latch candidate family, avoid duplicated screen.
    k=L.key[2];mask=(1<<(2*k))-1;best=inc;info=[];t=time.perf_counter()
    for o in range(1<<(2*k)):
        if o>(o^mask):continue
        z,b,d=L.presplits(o,best)
        if z['net']>best['net']:best=z
        info.append((o,d))
    return best,dict(orientations_presence=len(info),wall_s=time.perf_counter()-t,details=info)

def candidate_moves(L,model,birth=False):
    o=model['o'];K=model['K'];T=model['T'];seq=[cols(a,o) for a in L.args]
    syms=sorted(set(itertools.chain.from_iterable(seq)));U={u:j for j,u in enumerate(syms)};M=len(U)
    mat=np.full((L.n,max(map(len,seq))),M,dtype=np.int32)
    for i,x in enumerate(seq):
        mat[i,:len(x)]=[U[u] for u in x]
    table=np.tile(np.arange(K,dtype=np.int32)[:,None],(1,M+1))
    for (s,u),d in T.items():table[s,U[u]]=d
    st=np.zeros(L.n,dtype=np.int32);used=defaultdict(set);incoming=defaultdict(list)
    for q in mat.T:
        for s,u in set(zip(st.tolist(),q.tolist())):
            if u==M:continue
            mask=(st==s)&(q==u);used[s,u].update(np.flatnonzero(mask).tolist())
        st=table[st,q]
    assert np.array_equal(st,model['states'])
    cand=[]
    if not birth:
        for (s,u) in used:
            old=table[s,u]
            for d in range(K):
                if d==old:continue
                A=dict(T)
                if d==s:A.pop((s,syms[u]),None)
                else:A[s,syms[u]]=d
                cand.append((K,A))
    else:
        # Clone an actual state, redirect single used keys or evidence-
        # grouped keys with same dominant terminal result. No known op.
        for s in range(K):
            base=dict(T)
            for (p,u),d in T.items():
                if p==s:base[K,u]=d
            keys=[];groups=defaultdict(list)
            for (p,u),rr in used.items():
                if table[p,u]!=s:continue
                k=(p,syms[u]);keys.append(k)
                rr=np.array(sorted(rr),dtype=np.int32);rr=rr[L.labels[rr]>=0];v=np.bincount(L.labels[rr],weights=L.optw[rr],minlength=len(L.y))
                if len(rr) and len(v):groups[int(np.argmax(v))].append(k)
            R=[(k,) for k in keys]+[tuple(v) for v in groups.values() if len(v)>1]
            for Q in R:
                A=dict(base)
                for k in Q:A[k]=K
                cand.append((K+1,A))
    # Compare all generated moves by exact semantic FIT assignment;
    # merge same final vector retaining shortest code. Numeric UB for
    # proposal search, independently exact accepted score.
    eq={};t=time.perf_counter()
    for k,A in cand:
        M0=np.tile(np.arange(k,dtype=np.int32)[:,None],(1,M+1))
        for (s,u),d in A.items():M0[s,U[u]]=d
        v=np.zeros(L.n,dtype=np.int32)
        for x in mat.T:v=M0[v,x]
        size=len(topologywire(L.key,o,k,A));key=(k,v.tobytes())
        if key in eq and eq[key][0]<=size:continue
        ub=sum(L.optimistic(np.flatnonzero(v==s)) for s in range(k))-size*8*LN2
        eq[key]=(size,ub,k,A,v)
    best=model;tested=0
    for size,ub,k,A,v in sorted(eq.values(),key=lambda x:-x[1]):
        if ub<=best['net']:break
        z=L.fitassign(o,k,A,v);tested+=1
        if z['net']>best['net']:best=z
    return best,dict(birth=birth,used_keys=len(used),generated=len(cand),distinct_assignments=len(eq),
        actual_mode_fits=tested,wall_s=time.perf_counter()-t)

def improve(L,model,seconds):
    start=time.perf_counter();trail=[];it=0
    while time.perf_counter()-start<seconds:
        accepted=False
        for birth in (False,True):
            z,d=candidate_moves(L,model,birth);d['candidate_net']=z['net'];d['old_net']=model['net']
            if z is not model and z['net']>model['net']:
                yes,cert=exact_better(L,z,model);d['exact']=cert
                if yes:model=z;accepted=True
            d['accepted']=accepted;trail.append(d);it+=1
            if accepted:break
            if time.perf_counter()-start>=seconds:break
        if not accepted:break
    return model,dict(trail=trail,completed_local_search=not accepted,wall_s=time.perf_counter()-start)
