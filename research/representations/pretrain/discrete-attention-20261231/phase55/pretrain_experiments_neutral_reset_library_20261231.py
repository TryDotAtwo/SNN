"""All-use neutral reset marginal for noncommuting native operations,
and exact actual RLS1 dictionary/lookup-code solver over finite row menus.
Source-only, no corpus or synthetic fit.
"""
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from stable_residual import Residual,pack,unpack,Trace,neutral_weights,_lookup_cp,_row_cp
from stateful_renewal_inverse import primitive,packvec
from unpaired_context import uv,atom

FEE=F(28,5) # rigorously > 8 ln2, previous proof

def dot(a,b):return sum(x*y for x,y in zip(a,b))
def normrow(a,K):
    a=tuple(F(x)for x in a)
    if len(a)!=K or min(a)<0 or sum(a)!=1:raise ValueError("proper reset row")
    return a

def log_interval(q,tolerance):
    """Exact rational enclosure via range reduction q=m*2^e and
    atanh series on m in [1,2), no unbounded near-one convergence."""
    q,tol=F(q),F(tolerance)
    if q<=0 or tol<=0:raise ValueError("positive log")
    a,b=q.numerator,q.denominator;e=a.bit_length()-b.bit_length()
    if e>=0:
        if a<b<<e:e-=1
    elif a<<(-e)<b:e-=1
    m=q/(F(2)**e)
    if not 1<=m<2:raise AssertionError("range reduction")
    def series(x,tar):
        u=(x-1)/(x+1);u2=u*u;k=0;p=u;s=F(0)
        if not u:return F(0),F(0),0
        while True:
            s+=2*p/(2*k+1);k+=1;p*=u2
            tail=2*p/((2*k+1)*(1-u2))
            if tail<=tar:return s,s+tail,k
    l,h,n=series(m,tol/2)
    if not e:return l,h,n
    x,y,k=series(F(2),tol/(2*abs(e)))
    return (l+e*x,h+e*y,n+k)if e>0 else(l+e*y,h+e*x,n+k)

def contributions(M,T,*,gauge=None,log_width=None):
    """Per-realized (base row,byte,state) lower contribution for neutral
    path. Choose cheap quadratic lower or arbitrary positive log bound.
    log_width is requested TOTAL Jensen width for the whole trace."""
    K,A=M.K,M.A;used=set((b,x)for bs,ys in T.docs for b,x in zip(bs,ys));L={};terms=0
    if log_width is None:
        if gauge is None:raise ValueError("Taylor gauge required")
        gauge=tuple(F(d)for d in gauge)
        if len(gauge)!=K or min(gauge)<=0:raise ValueError("gauge")
        v=tuple(tuple(F(x)/d-1 for x in a)for a,d in zip(M.tilt,gauge));r=max(abs(x)for a in v for x in a)
        if r>=1:raise ValueError("Taylor tilt range")
        ev=tuple(tuple(dot(a,b)for a in v)for b in T.base)
        for b,x in used:L[b,x]=tuple(v[z][x]-ev[b][z]-v[z][x]**2/(2*(1-r)**2)for z in range(K))
        return L,None,terms
    width=F(log_width)
    if width<=0:raise ValueError("log width")
    tol=width/max(1,T.N)
    for b,x in used:
        a=[]
        for r in M.ratio(T.base[b],x):
            l,h,k=log_interval(r,tol);a.append(l);terms+=k
        L[b,x]=tuple(a)
    return L,width if T.N else F(0),terms

def backward_coeff(M,T,ell,*,D=None):
    """Exact linear marginal of EVERY shared reset row and initial.
    Noncommutative maps F_x respected in reverse order. Optional
    fixed-point backward rounding gives uniform objective error."""
    K,A=M.K,M.A;g=M.gamma
    if D is not None and(type(D)!=int or D<1):raise ValueError("precision")
    H=[[F(0)]*K for _ in range(A)];I=[F(0)]*K;steps=0;max_tick_bits=0
    if D is None:
        for bs,ys in T.docs:
            v=[F(0)]*K
            for b,x in zip(reversed(bs),reversed(ys)):
                for z in range(K):H[x][z]+=(1-g)*v[z]
                v=[q+g*v[M.ops[x][z]]for z,q in enumerate(ell[b,x])];steps+=K
            for z,a in enumerate(v):I[z]+=a
        err=F(0)
    else:
        # Accumulate integer V ticks first; common gamma,D divided once.
        U=[[0]*K for _ in range(A)];P=[0]*K
        for bs,ys in T.docs:
            v=[0]*K
            for b,x in zip(reversed(bs),reversed(ys)):
                for z in range(K):U[x][z]+=v[z]
                new=[]
                for z,a in enumerate(ell[b,x]):
                    q=a*D+g*v[M.ops[x][z]]
                    y=(2*q.numerator+q.denominator)//(2*q.denominator)
                    new.append(y);max_tick_bits=max(max_tick_bits,abs(y).bit_length())
                v=new;steps+=K
            for z,x in enumerate(v):P[z]+=x
        H=[[F(x,D)*(1-g)for x in a]for a in U];I=[F(x,D)for x in P]
        docs=sum(bool(y)for _,y in T.docs)
        err=F(T.N,2*D)+F(docs,2*D)/(1-g)if g<1 else F(T.N,2*D)
    return {"initial":tuple(I),"reset":tuple(tuple(a)for a in H),"uniform_error":err,"backward_updates":steps,"precision":D,"max_tick_bits":max_tick_bits}

def linear_value(C,M):
    return dot(C["initial"],M.initial)+sum(dot(a,b)for a,b in zip(C["reset"],M.reset))

def direct_neutral(M,T,ell):
    z=F(0)
    for bs,ys in T.docs:
        p=M.initial
        for b,x in zip(bs,ys):
            z+=dot(p,ell[b,x]);p=M.transition(p,x)
    return z

def record(row,f):
    return atom(packvec(primitive(row)))+atom(_lookup_cp(f))

class Budget(Exception):pass

class SolveReset:
    """Exact optimization of the specified rational neutral certificate
    minus conservative actual RLS1 wire fee, over finite offered reset
    and initial rows, fixed tilt,gamma,all F_x. Off comparator score0.
    Complete result = optimum of offered certificate, NOT true NLL.
    """
    def __init__(self,M,C,rows,initial,wire_cap,*,node_cap=None,edge_cap=None):
        self.M=M;self.C=C;self.K=M.K;self.A=M.A;self.cap=wire_cap;self.node_cap=node_cap;self.edge_cap=edge_cap
        if type(wire_cap)!=int or wire_cap<0 or any(v is not None and(type(v)!=int or v<0)for v in(node_cap,edge_cap)):raise ValueError("resources")
        if node_cap is None and edge_cap is None:raise ValueError("explicit resource contract")
        rows=tuple(sorted(set(normrow(a,self.K)for a in rows)))
        I=tuple(sorted(set(normrow(a,self.K)for a in initial)))
        if not rows or not I:raise ValueError("offered rows")
        self.I=tuple((a,dot(C["initial"],a),len(atom(packvec(primitive(a)))))for a in I)
        self.minI=min(x[2]for x in self.I);self.maxI=max(x[1]for x in self.I)
        self.groups=tuple(sorted(set(M.ops)))
        self.U=tuple(sorted(((record(a,f),a,f)for f in self.groups for a in rows),key=lambda x:x[0]))
        self.R=len(self.U);self.by=defaultdict(list)
        for j,(_,a,f)in enumerate(self.U):self.by[f].append(j)
        self.gain=tuple(tuple(dot(C["reset"][x],a)if f==M.ops[x]else None for _,a,f in self.U)for x in range(self.A))
        g=M.gamma;self.base=len(b'RLS1'+uv(self.K)+uv(self.A)+uv(g.numerator)+uv(g.denominator))+sum(len(atom(_row_cp(t)))for t in M.tilt)
        self.record_cost=tuple(len(atom(x[0]))for x in self.U)
        self.min_record={f:min(self.record_cost[j]for j in self.by[f])for f in self.groups}
        self.best=F(0);self.bestcp=b'';self.bestM=None;self.bestL=F(0);self.nodes=self.edges=self.dicts=self.modes=self.peak=0;self.dominated=0;self.pruned=0;self.upper_calls=0;self.final_trials=0
    def upper(self,i,chosen):
        self.upper_calls+=1
        allowed=set(chosen)|set(range(i,self.R));groups={self.U[j][2]for j in chosen}
        if any(not any(j in allowed for j in self.by[f])for f in self.groups):return None
        missing=[f for f in self.groups if f not in groups]
        mincount=len(chosen)+len(missing)
        minbytes=self.base+self.minI+len(uv(mincount))+sum(self.record_cost[j]for j in chosen)+sum(min(self.record_cost[j]for j in self.by[f]if j in allowed)for f in missing)+3
        if minbytes>self.cap:return None
        z=self.maxI
        for x,f in enumerate(self.M.ops):z+=max(self.gain[x][j]for j in self.by[f]if j in allowed)
        return z-FEE*minbytes
    def _admit_edge(self,final=False):
        if self.edge_cap is not None and self.edges+self.final_trials>=self.edge_cap:raise Budget("dp_edge_cap")
        if final:self.final_trials+=1
        else:self.edges+=1
    def _candidate(self,ids,D,p,pval):
        rows=tuple(self.U[D[j]][1]for j in ids);M=Residual(self.M.tilt,self.M.gamma,p,rows,self.M.ops)
        cp=pack(M);L=pval+sum(self.gain[x][D[j]]for x,j in enumerate(ids));obj=L-FEE*len(cp)
        if len(cp)<=self.cap and(obj>self.best or obj==self.best and(len(cp),cp)<(len(self.bestcp),self.bestcp)):
            self.best=obj;self.bestcp=cp;self.bestM=M;self.bestL=L
        return len(cp)
    def _mode(self,D,default):
        self.modes+=1;k=len(D);const=self.base+len(uv(k))+sum(self.record_cost[j]for j in D)
        # DP keys (override count, payload bytes). In dense mode count0.
        # Payload equal-length lex ordering preserved under append.
        dp={(0,0):(F(0),b'',())}
        def lookup_len(n,b):
            return 1+b if default is None else 1+len(uv(default))+len(uv(n))+b
        def claimed(n,b,init):
            l=lookup_len(n,b);return const+init+len(uv(l))+l
        for x,f in enumerate(self.M.ops):
            opts={}
            for j,glob in enumerate(D):
                if self.U[glob][2]!=f:continue
                if default is None:n=0;raw=uv(j)
                elif j==default:n=0;raw=b''
                else:n=1;raw=uv(x)+uv(j)
                z=(self.gain[x][glob],raw,j);key=(n,len(raw));old=opts.get(key)
                if old is None or z[0]>old[0]or z[0]==old[0]and z[1]<old[1]:opts[key]=z
            nd={}
            for (n,b),(score,raw,ids)in dp.items():
                for (dn,db),(gain,s,j)in opts.items():
                    self._admit_edge();k0=(n+dn,b+db)
                    if claimed(*k0,self.minI)>self.cap:continue
                    v=(score+gain,raw+s,ids+(j,));old=nd.get(k0)
                    if old is None or v[0]>old[0]or v[0]==old[0]and v[1]<old[1]:nd[k0]=v
            # Safe same-count Pareto: lookup costs strictly increase
            # with payload length, all later options independent.
            dp={};prev={}
            for (n,b),v in sorted(nd.items()):
                if n in prev and v[0]<=prev[n]:self.dominated+=1;continue
                dp[n,b]=v;prev[n]=v[0]
            self.peak=max(self.peak,len(nd))
            if not dp:return
        for (n,b),(score,raw,ids)in dp.items():
            for p,pval,ilen in self.I:
                if claimed(n,b,ilen)<=self.cap:
                    self._admit_edge(final=True)
                    actual=self._candidate(ids,D,p,pval)
                    assert actual<=claimed(n,b,ilen)
    def _dictionary(self,D):
        self.dicts+=1
        self._mode(D,None)
        for d in range(len(D)):self._mode(D,d)
    def solve(self):
        U=self.upper(0,());stack=[]if U is None else[(0,(),U)];blocked=None;reason=None
        while stack:
            if self.node_cap is not None and self.nodes>=self.node_cap:reason="node_cap";break
            i,D,U=stack.pop();self.nodes+=1
            if U<self.best:self.pruned+=1;continue
            if i==self.R:
                try:self._dictionary(D)
                except Budget as e:blocked=U;reason=str(e);break
                continue
            children=[]
            for ND in (D,D+(i,)):
                z=self.upper(i+1,ND)
                if z is not None and z>=self.best:children.append((i+1,ND,z))
                else:self.pruned+=1
            stack.extend(sorted(children,key=lambda x:(x[2],x[1])))
        up=max([self.best]+[a[2]for a in stack]+([]if blocked is None else[blocked]))
        err=self.C["uniform_error"];lo=self.best-err if self.bestM is not None else F(0)
        return {"status":"complete"if reason is None else"unresolved_"+reason,"model":self.bestM,"checkpoint":self.bestcp,"bytes":len(self.bestcp),"measured_margin":self.best,"measured_upper":up,"true_certificate_lower":lo,"true_certificate_upper":max(F(0),up+err),"linear_score":self.bestL,"rounding_error":err,"nodes":self.nodes,"dp_edges":self.edges,"dictionaries":self.dicts,"lookup_modes":self.modes,"peak_dp_states":self.peak,"dominated_dp_states":self.dominated,"pruned_nodes":self.pruned,"upper_calls":self.upper_calls,"final_pack_trials":self.final_trials}

def optimize(M,T,rows,initial,wire_cap,*,gauge=None,log_width=None,D=None,node_cap=None,edge_cap=None):
    ell,w,terms=contributions(M,T,gauge=gauge,log_width=log_width)
    C=backward_coeff(M,T,ell,D=D);z=SolveReset(M,C,rows,initial,wire_cap,node_cap=node_cap,edge_cap=edge_cap).solve()
    return z|{"coefficients":C,"log_terms":terms,"jensen_lower_leaf_gap":w,"actual_jensen_upper":None if w is None else z["true_certificate_upper"]+w}
