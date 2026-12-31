"""Actual signed packed state for shared minimal integer realization.
Coordinate widths from rigorous recurrence envelope or exact reachable
coordinate ranges on a declared finite horizon. No shadow history.
"""
from fractions import Fraction as F
from math import comb
from time import perf_counter
import hashlib
import pretrain_native_shared_lattice_20261231 as C
import pretrain_native_rational_relative_20261231 as A
import pretrain_native_rational_relative_deploy_20261231 as R
import pretrain_native_relative_kernel_20261231 as W
from pretrain_native_relative_packed_20261231 import get,put
import pretrain_native_fresh_lexical_20261231 as L

class WidthProof:
    def __init__(self,M,classification=None):
        t=perf_counter();g=A.classify(M.p) if classification is None else classification
        if not R.validate_good(M.p,g):raise L.Limit('not a certified good integer recurrence')
        self.M=M;self.g=g;self.s=M.r-g['zero_multiplicity'];self.B=[0]*M.n;self.finite=[0]*M.n
        r=M.r;n=M.n;Q=M.p[::-1];ops=0;mx=[[0]*n for _ in range(r)]
        for u in M.U:
            v=M.dense(u);S=[];z=[0]*n
            for d,a in enumerate(M.p):
                if a:
                    for j,x in enumerate(v):z[j]+=a*x;ops+=2
                if d<r:
                    S.append(v)
                    for j,x in enumerate(v):mx[d][j]=max(mx[d][j],abs(x))
                    v,b=M.advance(v);ops+=b
            if any(z):raise ValueError('unsigned recurrence width proof fails p(A)u=0')
            for j in range(n):
                N=0
                for d in range(r):
                    x=0
                    for i in range(d+1):
                        if Q[i]:x+=Q[i]*S[d-i][j];ops+=2
                    N+=abs(x);ops+=1
                self.B[j]=max(self.B[j],N)
        self.finite=tuple(sum(x[j] for x in mx) for j in range(n));self.B=tuple(self.B)
        self.meta=dict(proof_core_ops=ops,proof_seconds=perf_counter()-t,temporary_sequence_records_upper=2*r*n+4*n,
                       numerator_majorants=self.B,finite_bounds=self.finite,nonzero_root_degree=self.s)
    def coarse(self,H):
        if type(H) is not int or H<0:raise ValueError('horizon')
        if self.s:
            B=tuple(x*comb(H+self.s-1,self.s) for x in self.B) if H else (0,)*self.M.n
        else:B=self.finite
        return tuple((-x,x) for x in B)
    def exact(self,H,max_records=None,max_ops=None):
        """Sharp coordinate-wise ranges for EACH separate class lane
        over all histories <=H, with independently chosen keys and
        optional empty or other-class at each lag. Not joint entropy min.
        """
        if type(H) is not int or H<0:raise ValueError('horizon')
        M=self.M;n=M.n;t=perf_counter()
        if max_records is not None and (2*M.K+3)*n>max_records:raise L.Limit('exact range logical records cap')
        V=[M.dense(u) for u in M.U];lo=[0]*n;hi=[0]*n;ops=0;steps=0
        for d in range(H):
            if not any(any(x) for x in V):break
            for i in range(n):
                lo[i]+=min(0,min(v[i] for v in V));hi[i]+=max(0,max(v[i] for v in V));ops+=2
            steps+=1
            if d+1<H:
                Z=[]
                for v in V:
                    x,q=M.advance(v);ops+=q;Z.append(x)
                V=Z
            if max_ops is not None and ops>max_ops:raise L.Limit('exact range arithmetic cap')
        return tuple(zip(lo,hi)),dict(range_core_ops=ops,range_steps=steps,range_records=(2*M.K+3)*n,range_seconds=perf_counter()-t)
def widths(ranges):return tuple((hi-lo).bit_length() for lo,hi in ranges)
def payload_bits(M,ranges):return M.A*sum(widths(ranges))
def header(M,t,H,mode):
    return b'RLS1'+hashlib.sha256(C.pack(M)).digest()+W.uint(t)+W.uint(H)+bytes([int(mode=='exact')])
def state_upper(M,H,ranges,mode):
    return len(header(M,H,H,mode))+(payload_bits(M,ranges)+7)//8

class Packed:
    def __init__(self,M,H,proof=None,ranges=None,mode='coarse',max_state_bytes=None,grow=False):
        self.M=M;self.G=WidthProof(M) if proof is None else proof
        if self.G.M is not M:raise ValueError('width proof model identity')
        self.H=H;self.t=0;self.mode=mode;self.cap=max_state_bytes;self.grow=grow
        if mode not in ('coarse','exact'):raise ValueError('range mode')
        if ranges is None:ranges=self.G.coarse(H) if mode=='coarse' else self.G.exact(H)[0]
        # Internal callers supply ranges from the above exact proof;
        # standalone restore regenerates. External untrusted intervals
        # must not be supplied as a purported bound.
        self.ranges=tuple(ranges);self._layout()
        if self.cap is not None and self.state_upper()>self.cap:raise L.Limit('signed lattice state cap')
        self.buf=bytearray((self.bits+7)//8);self.ops=self.reads=self.writes=self.repacks=self.temp_records=0
        for i,(lo,hi) in enumerate(self.ranges):
            for c in range(M.A):self._put(i,c,0)
    def _layout(self):
        self.w=widths(self.ranges);self.off=[];a=0
        for w in self.w:self.off.append(a);a+=w*self.M.A
        self.bits=a
    def state_upper(self):return state_upper(self.M,self.H,self.ranges,self.mode)
    def _get(self,i,c):
        self.reads+=1;w=self.w[i];lo,_=self.ranges[i]
        return lo+(get(self.buf,self.off[i]+c*w,w) if w else 0)
    def _put(self,i,c,x):
        lo,hi=self.ranges[i]
        if not lo<=x<=hi:raise OverflowError('signed certified reachable interval')
        self.writes+=1;w=self.w[i]
        if w:put(self.buf,self.off[i]+c*w,w,x-lo)
    def grow_to(self,H):
        if H<self.H:raise ValueError('grow horizon')
        r=self.G.coarse(H) if self.mode=='coarse' else self.G.exact(H)[0]
        if self.cap is not None and state_upper(self.M,H,r,self.mode)>self.cap:raise L.Limit('grown signed lattice cap')
        if r!=self.ranges:
            old=tuple(tuple(self._get(i,c) for c in range(self.M.A)) for i in range(self.M.n));self.temp_records=max(self.temp_records,self.M.n*self.M.A)
            self.ranges=r;self._layout();self.buf=bytearray((self.bits+7)//8)
            for i,v in enumerate(old):
                for c,x in enumerate(v):self._put(i,c,x)
            self.repacks+=1
        self.H=H
    def step(self,k,y):
        M=self.M;M.check(k,y)
        if self.t>=self.H:
            if not self.grow:raise L.Limit('fixed horizon')
            self.grow_to(self.t+1)
        X=[[0]*M.A for i in range(M.n)]
        for i,R0 in enumerate(M.P):
            if not R0:continue
            v=tuple(self._get(i,c) for c in range(M.A))
            if not any(v):continue
            for j,w in R0:
                if w==1:
                    for c,x in enumerate(v):X[j][c]+=x;self.ops+=1
                elif w==-1:
                    for c,x in enumerate(v):X[j][c]-=x;self.ops+=1
                else:
                    for c,x in enumerate(v):X[j][c]+=w*x;self.ops+=2
        if k is not None:
            for i,w in M.U[k]:X[i][y]+=w;self.ops+=1
        for i,v in enumerate(X):
            for c,x in enumerate(v):self._put(i,c,x)
        self.t+=1;self.temp_records=max(self.temp_records,M.n*M.A+M.A)
    def counts(self,q):
        M=self.M;M.query(q);v=list(M.prior[q])
        for i,w in M.R[q]:
            for c in range(M.A):
                x=self._get(i,c)
                if w==1:v[c]+=x;self.ops+=1
                elif w==-1:v[c]-=x;self.ops+=1
                else:v[c]+=w*x;self.ops+=2
        if any(x<=0 for x in v):raise ValueError('nonnegative kernel contract violated at query')
        return tuple(v)
    def law(self,q):
        v=self.counts(q);z=sum(v);return tuple(F(x,z) for x in v)
    def snapshot(self):return header(self.M,self.t,self.H,self.mode)+bytes(self.buf)
    @classmethod
    def restore(cls,M,w,max_state_bytes=None,grow=False,max_range_records=None,max_range_ops=None):
        r=W.Reader(w)
        if r.get(4)!=b'RLS1' or r.get(32)!=hashlib.sha256(C.pack(M)).digest():raise ValueError('lattice identity')
        t,H=r.u(),r.u();v=r.get(1)[0]
        if v not in (0,1) or t>H:raise ValueError('state header')
        mode='exact' if v else 'coarse';P=WidthProof(M);ranges=P.exact(H,max_range_records,max_range_ops)[0] if v else P.coarse(H)
        o=cls(M,H,P,ranges,mode,max_state_bytes,grow);x=r.get(len(o.buf))
        if r.i!=len(w) or x and o.bits%8 and x[-1]>>(o.bits%8):raise ValueError('payload padding')
        o.buf[:]=x;o.t=t
        for i,(a,b) in enumerate(ranges):
            for c in range(M.A):
                if not a<=o._get(i,c)<=b:raise ValueError('signed offset code')
        return o
    def report(self):
        return dict(method='signed_lattice',range_mode=self.mode,t=self.t,horizon=self.H,
                    model_bytes=len(C.pack(self.M)),payload_bits=self.bits,payload_bytes=len(self.buf),state_wire_bytes=len(self.snapshot()),
                    widths=self.w,ranges=self.ranges,integer_core_ops=self.ops,
                    field_reads=self.reads,field_writes=self.writes,temp_integer_records=self.temp_records,repacks=self.repacks)

def plan(M,H,queries=None,max_state_bytes=None,max_model_bytes=None,max_core_ops=None,prefer='core',grow=False,
         max_basis_records=None,max_generator_records=None,max_lattice_ops=None,max_range_records=None,max_range_ops=None,
         probe_lattice=True):
    """Ordinary exact shared implementation selection. Same normalized
    primitive scale in all backends, explicit remaining core proxy /
    byte objective, full preparation/tariff not assumed free. Exact
    coordinate range probe only when admitted and memory might change
    feasibility or choice. Rational bad class history fallback."""
    t=perf_counter();g=A.classify(M.p);orig=M
    if type(H) is not int or H<0:raise ValueError('horizon')
    if queries is None:queries=H
    if type(queries) is not int or queries<0:raise ValueError('query count')
    good=g['memory'] in ('constant','logarithmic')
    if all(x.denominator==1 for x in M.p):M,scales=C.primitive(M)
    else:scales=tuple(F(1) for q in range(M.Q))
    base_wire=len(R.pack(M));V=[];meta=dict(classification=g,projective_scales=scales,source_model_bytes=len(R.pack(orig)),primitive_model_bytes=base_wire)
    def add(method,wire,b,c,unit,model,proof=None,ranges=None,mode=None):
        admitted=(max_state_bytes is None or b<=max_state_bytes) and (max_model_bytes is None or wire<=max_model_bytes) and (max_core_ops is None or c<=max_core_ops)
        z=dict(method=method,model_bytes=wire,state_bytes=b,core_upper=c,unit=unit,admitted=admitted)
        V.append((z,model,proof,ranges,mode))
    hb=len(R.header(b'RCH1',M,H,H))+(H*(M.K*M.A).bit_length()+7)//8
    add('history',base_wire,hb,queries*H*(1+2*M.K*M.r),'rational',M)
    if good:
        G=R.Good(M,g);pb=len(R.header(b'RCS1',M,H,H))+(G.report(H)['payload_bits']+7)//8
        pc=H*M.Q*(2*M.A*sum(bool(x) for x in G.p[:-1])+M.r)+queries*M.A
        add('companion',base_wire,pb,pc,'integer',M)
        if probe_lattice:
            s=perf_counter()
            try:
                Z,L0,cert=C.compile_lattice(M,max_basis_records,max_generator_records,max_lattice_ops)
                P=WidthProof(Z,g);lo=P.coarse(H);wire=len(C.pack(Z));c=H*(2*Z.A*sum(map(len,Z.P))+max(map(len,Z.U),default=0))+queries*(2*Z.A*max(map(len,Z.R),default=0))
                b=state_upper(Z,H,lo,'coarse');add('lattice',wire,b,c,'integer',Z,P,lo,'coarse')
                meta.update(lattice=L0|dict(width_proof=P.meta),lattice_compile_seconds=perf_counter()-s)
                # Exact range refinement can affect memory cap or a
                # physical-memory/code choice; require explicit allowed
                # work budget, do not probe by default or pretend free.
                potential=((max_state_bytes is not None and b>max_state_bytes) or prefer=='memory') and (max_model_bytes is None or wire<=max_model_bytes) and (max_core_ops is None or c<=max_core_ops)
                if max_range_ops is not None and potential:
                    u=perf_counter()
                    try:r,info=P.exact(H,max_range_records,max_range_ops);bb=state_upper(Z,H,r,'exact');add('lattice_exact_range',wire,bb,c,'integer',Z,P,r,'exact');meta['exact_range']=info
                    except L.Limit as e:meta['failed_range']=dict(reason=str(e),seconds=perf_counter()-u)
            except L.Limit as e:meta['failed_lattice']=dict(reason=str(e),seconds=perf_counter()-s)
    z=[x for x in V if x[0]['admitted']]
    if not z:raise L.Limit('no exact shared backend admitted')
    if prefer=='core':key=lambda x:(x[0]['core_upper'],x[0]['model_bytes']+x[0]['state_bytes'],x[0]['method'])
    elif prefer=='memory':key=lambda x:(x[0]['state_bytes'],x[0]['model_bytes'],x[0]['core_upper'],x[0]['method'])
    elif prefer=='code':key=lambda x:(x[0]['model_bytes'],x[0]['state_bytes'],x[0]['core_upper'],x[0]['method'])
    else:raise ValueError('declared preference')
    a,N,P,r,mode=min(z,key=key)
    if a['method']=='history':o=R.History(N,H,max_state_bytes,grow)
    elif a['method']=='companion':o=R.Companion(N,H,max_state_bytes,g,grow)
    else:o=Packed(N,H,P,r,mode,max_state_bytes,grow)
    return o,meta|dict(plans=tuple(x[0] for x in V),chosen=a,seconds=perf_counter()-t)
