"""Actual bit-packed exact integer moment memory and full-history
fallback for relative-position kernel. Unit SCC rotation changes logical
slot mapping instead of copying every age bucket. No shadow history.
"""
from collections import defaultdict
from time import perf_counter
import hashlib
import pretrain_native_relative_kernel_20261231 as C
import pretrain_native_fresh_lexical_20261231 as L

def get(buf,off,w):
    j,k=divmod(off,8);n=(k+w+7)//8
    return (int.from_bytes(buf[j:j+n],'little')>>k)&((1<<w)-1)
def put(buf,off,w,x):
    if not 0<=x<1<<w:raise OverflowError('certified packed width exceeded')
    j,k=divmod(off,8);n=(k+w+7)//8
    v=int.from_bytes(buf[j:j+n],'little');mask=((1<<w)-1)<<k
    buf[j:j+n]=((v&~mask)|(x<<k)).to_bytes(n,'little')
def wire_header(tag,M,t,H):
    return tag+hashlib.sha256(C.pack(M)).digest()+C.uint(t)+C.uint(H)

class Packed:
    """Each graph vertex has A fields: total mass + first A−1 class
    counts, last class determined exactly. All live integer payload
    actually in bytearray, no full precision shadow or raw history.
    """
    def __init__(self,M,H,max_state_bytes=None,grow=False):
        self.M=M;self.G=C.Growth(M);self.H=H;self.t=0;self.cap=max_state_bytes;self.grow=grow
        self.w=self.G.widths(H);self._layout()
        if max_state_bytes is not None and self.state_wire_upper()>max_state_bytes:raise L.Limit('packed state wire cap')
        self.buf=bytearray((self.bits+7)//8);self.cross=[];self.clear=[]
        for i,R in enumerate(M.P):
            g=self.G.where[i];unit=self.G.unit[g]
            c=tuple((j,w) for j,w in R if not(unit and self.G.where[j]==g))
            if c:self.cross.append((i,c))
            if not unit:self.clear.append(i)
        self.ops=self.field_reads=self.field_writes=self.peak_temp_records=self.repacks=self.repack_field_ops=0
    def _layout(self):
        self.offset=[];self.at={};off=0
        for g,V in enumerate(self.G.cycle_order):
            self.offset.append(off)
            for k,i in enumerate(V):self.at[i]=g,k
            off+=len(V)*self.M.A*self.w[g]
        self.bits=off
    def state_wire_upper(self):
        return len(wire_header(b'RPS1',self.M,self.H,self.H))+(self.bits+7)//8
    def _slot(self,i):
        g,p=self.at[i];V=self.G.cycle_order[g]
        if self.G.unit[g]:p=(p-self.t)%len(V)
        w=self.w[g];return self.offset[g]+p*self.M.A*w,w
    def _get(self,i):
        a,w=self._slot(i);self.field_reads+=self.M.A
        return tuple(get(self.buf,a+j*w,w) for j in range(self.M.A))
    def _put(self,i,v):
        a,w=self._slot(i);self.field_writes+=self.M.A
        for j,x in enumerate(v):put(self.buf,a+j*w,w,x)
    def logical(self):
        return tuple(self._get(i) for i in range(self.M.n))
    def grow_to(self,H):
        if H<self.H:raise ValueError('only grow horizon')
        w=self.G.widths(H);bits=sum(len(V)*self.M.A*b for V,b in zip(self.G.groups,w))
        if self.cap is not None and len(wire_header(b'RPS1',self.M,H,H))+(bits+7)//8>self.cap:raise L.Limit('grown state wire cap')
        if w!=self.w:
            old=self.logical();self.w=w;self._layout();self.buf=bytearray((self.bits+7)//8)
            for i,v in enumerate(old):self._put(i,v)
            self.repacks+=1;self.repack_field_ops+=2*self.M.A*self.M.n
            self.peak_temp_records=max(self.peak_temp_records,self.M.A*self.M.n)
        self.H=H
    def step(self,key,y):
        M=self.M;M.check_event(key,y)
        if self.t>=self.H:
            if not self.grow:raise L.Limit('fixed horizon')
            self.grow_to(self.t+1)
        d={}
        def ensure(i):
            if i not in d:d[i]=[0]*M.A
            return d[i]
        for i,R in self.cross:
            v=self._get(i)
            if not v[0]:continue
            for j,w in R:
                a=ensure(j)
                if w==1:
                    for k,x in enumerate(v):a[k]+=x;self.ops+=1
                else:
                    for k,x in enumerate(v):a[k]+=w*x;self.ops+=2
        for i in self.clear:self._put(i,(0,)*M.A)
        self.t+=1 # unit-cycle actual rotation: pointer only
        if key is not None:
            for j,w in M.U[key]:
                a=ensure(j);a[0]+=w;self.ops+=1
                if y<M.A-1:a[y+1]+=w;self.ops+=1
        self.peak_temp_records=max(self.peak_temp_records,len(d)*M.A)
        for i,v in d.items():
            a=self._get(i);z=tuple(x+y for x,y in zip(a,v));self.ops+=M.A
            self._put(i,z)
    def counts(self,q):
        M=self.M;M.check_query(q);p=M.prior[q];v=[sum(p)]+list(p[:-1]);self.ops+=M.A
        for i,w in M.R[q]:
            a=self._get(i)
            if w==1:
                for j,x in enumerate(a):v[j]+=x;self.ops+=1
            else:
                for j,x in enumerate(a):v[j]+=w*x;self.ops+=2
        x=v[0]-sum(v[1:]);self.ops+=M.A
        if x<=0:raise ArithmeticError('proper class moments')
        return tuple(v[1:])+(x,)
    def snapshot(self):return wire_header(b'RPS1',self.M,self.t,self.H)+bytes(self.buf)
    @classmethod
    def restore(cls,M,w,max_state_bytes=None,grow=False):
        r=C.Reader(w)
        if r.get(4)!=b'RPS1' or r.get(32)!=hashlib.sha256(C.pack(M)).digest():raise ValueError('packed model identity')
        t,H=r.u(),r.u();p=cls(M,H,max_state_bytes,grow)
        if t>H:raise ValueError('time outside horizon')
        q=r.get(len(p.buf))
        if r.i!=len(w) or q and p.bits%8 and q[-1]>>(p.bits%8):raise ValueError('payload padding')
        p.buf[:]=q;p.t=t
        b=p.G.bounds(t)
        for i,v in enumerate(p.logical()):
            if sum(v[1:])>v[0] or b is not None and v[0]>b[p.G.where[i]]:raise ValueError('invalid class moment')
        return p
    def report(self):
        return dict(method='packed',t=self.t,horizon=self.H,payload_bytes=len(self.buf),payload_bits=self.bits,state_wire_bytes=len(self.snapshot()),
                    state_wire_upper=self.state_wire_upper(),integer_core_ops=self.ops,field_reads=self.field_reads,field_writes=self.field_writes,
                    peak_temp_records=self.peak_temp_records,repacks=self.repacks,repack_field_ops=self.repack_field_ops,growth=self.G.report(self.H))

class History:
    """Exact fallback: store full chronological key/value/empty codes in
    packed buffer; for query compute backward raw lag kernel. No hidden
    direct recurrent state, same normalized probability semantics."""
    def __init__(self,M,H,max_state_bytes=None,grow=False):
        if type(H) is not int or H<0:raise ValueError('horizon')
        self.M=M;self.H=H;self.t=0;self.cap=max_state_bytes;self.grow=grow;self.w=(M.K*M.A).bit_length()
        if max_state_bytes is not None and self.state_wire_upper()>max_state_bytes:raise L.Limit('history state wire cap')
        self.buf=bytearray((self.w*H+7)//8);self.ops=0;self.field_reads=0;self.field_writes=0
    def state_wire_upper(self):return len(wire_header(b'RPH1',self.M,self.H,self.H))+(self.w*self.H+7)//8
    def step(self,k,y):
        self.M.check_event(k,y)
        if self.t>=self.H:
            if not self.grow:raise L.Limit('fixed horizon')
            H=self.t+1
            if self.cap is not None and len(wire_header(b'RPH1',self.M,H,H))+(self.w*H+7)//8>self.cap:raise L.Limit('grown history cap')
            self.buf.extend(b'\0'*((self.w*H+7)//8-len(self.buf)));self.H=H
        put(self.buf,self.t*self.w,self.w,0 if k is None else 1+k*self.M.A+y);self.t+=1;self.field_writes+=1
    def counts(self,q):
        M=self.M;M.check_query(q);v=list(M.prior[q]);r=dict(M.R[q])
        for t in range(self.t-1,-1,-1):
            z=get(self.buf,t*self.w,self.w);self.field_reads+=1
            if z:
                k,y=divmod(z-1,M.A);v[y]+=sum(w*r.get(i,0) for i,w in M.U[k]);self.ops+=2*len(M.U[k])+1
            if t:
                D={}
                for i,R in enumerate(M.P):
                    x=sum(w*r.get(j,0) for j,w in R);self.ops+=2*len(R)
                    if x:D[i]=x
                r=D
        return tuple(v)
    def snapshot(self):return wire_header(b'RPH1',self.M,self.t,self.H)+bytes(self.buf)
    @classmethod
    def restore(cls,M,w,max_state_bytes=None,grow=False):
        r=C.Reader(w)
        if r.get(4)!=b'RPH1' or r.get(32)!=hashlib.sha256(C.pack(M)).digest():raise ValueError('history model identity')
        t,H=r.u(),r.u();o=cls(M,H,max_state_bytes,grow)
        if t>H:raise ValueError('time')
        q=r.get(len(o.buf))
        if r.i!=len(w) or q and H*o.w%8 and q[-1]>>(H*o.w%8):raise ValueError('payload')
        o.buf[:]=q;o.t=t
        if any(get(o.buf,j*o.w,o.w)>M.K*M.A for j in range(t)):raise ValueError('event code')
        return o
    def report(self):return dict(method='history',t=self.t,horizon=self.H,payload_bits=self.H*self.w,payload_bytes=len(self.buf),
                                 state_wire_bytes=len(self.snapshot()),state_wire_upper=self.state_wire_upper(),integer_core_ops=self.ops,
                                 field_reads=self.field_reads,field_writes=self.field_writes)

def representation_plans(M,H,queries=None,max_state_bytes=None,max_model_bytes=None,max_core_ops=None):
    """Compare exact trimmed and weighted-positive quotient representations,
    each with packed cycles and direct history. Query domain immutable."""
    t=perf_counter()
    if type(H) is not int or H<0:raise ValueError('horizon')
    if queries is None:queries=H # declared LM consumer default one per tick
    if type(queries) is not int or queries<0:raise ValueError('query count')
    M0,S=C.trim(M);QQ,q=C.common_quotient((M0,));V=[('trimmed',M0)]
    if QQ[0]!=M0:V.append(('quotient',QQ[0]))
    plans=[];admitted=[]
    for name,m in V:
        G=C.Growth(m);wire=C.pack(m);A=m.A;cross=[]
        for i,R in enumerate(m.P):
            g=G.where[i];cross.extend((j,w) for j,w in R if not(G.unit[g] and G.where[j]==g))
        e=sum(map(len,m.P));u=max(map(len,m.U),default=0);r=max(map(len,m.R),default=0)
        pc=H*(A*(sum(1+(w!=1) for j,w in cross)+len(cross)+u)+2*u)+queries*(2*A*r+2*A)
        hc=queries*H*(2*e+2*u+1)
        bits=G.report(H)['packed_payload_bits'];pb=len(wire_header(b'RPS1',m,H,H))+(bits+7)//8
        hb=len(wire_header(b'RPH1',m,H,H))+(H*(m.K*m.A).bit_length()+7)//8
        for backend,b,c in (('packed',pb,pc),('history',hb,hc)):
            ok=(max_model_bytes is None or len(wire)<=max_model_bytes) and (max_state_bytes is None or b<=max_state_bytes) and (max_core_ops is None or c<=max_core_ops)
            z=dict(representation=name,backend=backend,model_bytes=len(wire),state_bytes=b,core_ops_upper=c,admitted=ok,states=m.n)
            plans.append(z)
            if ok:admitted.append((z,m))
    return admitted,dict(source_states=M.n,trimmed_states=M0.n,source_model_bytes=len(C.pack(M)),quotient=q,plans=plans,queries=queries,planning_seconds=perf_counter()-t)

def plan(M,H,queries=None,max_state_bytes=None,max_model_bytes=None,max_core_ops=None,grow=False,prefer='core'):
    """Resource-aware exact representation selection. Lexicographic
    declared objective: core operation upper then model+state bytes, or
    actual model wire then state bytes/core for code-trained candidate.
    No fabricated scalar hardware tariff or wall-optimality claim."""
    t=perf_counter();V,meta=representation_plans(M,H,queries,max_state_bytes,max_model_bytes,max_core_ops)
    if not V:raise L.Limit('no admitted exact backend')
    if prefer=='core':key=lambda zm:(zm[0]['core_ops_upper'],zm[0]['model_bytes']+zm[0]['state_bytes'],zm[0]['representation'],zm[0]['backend'])
    elif prefer=='code':key=lambda zm:(zm[0]['model_bytes'],zm[0]['state_bytes'],zm[0]['core_ops_upper'],zm[0]['representation'],zm[0]['backend'])
    else:raise ValueError('declared preference')
    z,m=min(V,key=key);k=z['backend'];o=(Packed if k=='packed' else History)(m,H,max_state_bytes,grow)
    return o,meta|dict(chosen=k,representation=z['representation'],retained_states=m.n,model_bytes=z['model_bytes'],
                      selected_state_bytes=z['state_bytes'],selected_core_ops_upper=z['core_ops_upper'],
                      seconds=perf_counter()-t,growth=C.Growth(m).report(H))
