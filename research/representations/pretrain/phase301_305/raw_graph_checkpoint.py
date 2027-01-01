"""Portable trained input-only RGP1 continuation and exact raw reader.

No training raw replay on restoration. Full actual JML1 PPM+role state
stored once, plus exact graph/clock state. Field-boundary only; all
pending parser/prediction state absent. Snapshot structural validation
does not claim arbitrary state is a reachable historical trajectory.
"""
from fractions import Fraction as F
from causal_native_package import u,blob,Reader as Code,finish,index
from raw_graph_language import Model,Image,Clock,Engine,Segment,STOP
from persistent_incidence_memory import Graph
from role_capture_local import LocalReader
from phase202_input_trained_state import encode as old_encode,decode as old_decode
from role_capture_state import role_state_wire
from jmr_online import categorical,qbytes
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from secrets import randbits


def graph_validate(M,I):
    G=I.graph
    if getattr(G,'carrier',None)is not None:raise ValueError('actual exact physical graph state required')
    if not isinstance(G,Graph)or G.spec!=M.program.spec or type(G.next_id)is not int or G.next_id<0 or type(I.next_h)is not int or I.next_h<0:
        raise ValueError("actual typed committed graph state")
    V=dict(G.vertices);B=dict(G.live);K=dict(I.keys);E=dict(G.edges)
    if len(V)!=len(G.vertices)or len(B)!=len(G.live)or len(K)!=len(I.keys)or len(E)!=len(G.edges)or len(set(B.values()))!=len(B):
        raise ValueError("actual unique graph state identities")
    if tuple(sorted(V.items()))!=G.vertices or tuple(sorted(B.items()))!=G.live or tuple(sorted(K.items()))!=I.keys or tuple(sorted(E.items()))!=G.edges:
        raise ValueError("actual canonical graph state order")
    if any(type(v)is not int or not 0<=v<G.next_id or type(t)is not int or t<0 for v,t in V.items())or any(type(h)is not int or not 0<=h<I.next_h or type(v)is not int or v not in V for h,v in B.items()):
        raise ValueError("actual retained typed graph ordinals")
    if any(type(n)is not int or type(w)is not bytes or h not in B or V[B[h]]!=n for (n,w),h in K.items()):
        raise ValueError("actual live raw key aliases")
    for (r,p),c in E.items():
        T=G.spec.ports[index(r,len(G.spec.ports))]
        if type(p)is not tuple or len(p)!=len(T)or any(v not in V or V[v]!=t for v,t in zip(p,T))or type(c)is not int or c<=0:
            raise ValueError("actual weighted typed graph edge")
    return I

def graph_wire(M,I):
    I=graph_validate(M,I);G=I.graph
    return b"RGI1"+u(G.next_id)+u(I.next_h)+u(len(G.vertices))+b"".join(u(v)+u(t)for v,t in G.vertices)+u(len(G.live))+b"".join(u(h)+u(v)for h,v in G.live)+u(len(I.keys))+b"".join(u(n)+blob(w)+u(h)for (n,w),h in I.keys)+u(len(G.edges))+b"".join(u(r)+b"".join(map(u,p))+u(c)for (r,p),c in G.edges)

def graph_read(M,w,L):
    A=Arena(L);R=Code(w);S=M.program.spec
    try:
        A.add(len(w))
        if R.raw(4)!=b"RGI1":raise ValueError("actual raw graph state")
        nv,nh=R.uint(),R.uint();V=[];B=[];K=[];E=[]
        for _ in range(R.uint()):A.add(2);V.append((R.uint(),R.uint()))
        for _ in range(R.uint()):A.add(2);B.append((R.uint(),R.uint()))
        for _ in range(R.uint()):
            n,b,h=R.uint(),R.blob(),R.uint();A.add(2+len(b));K.append(((n,b),h))
        for _ in range(R.uint()):
            r=R.uint();p=tuple(R.uint()for _ in S.ports[index(r,len(S.ports))]);c=R.uint()
            if L.bits is not None and c.bit_length()>L.bits:raise Refused("actual graph count limb")
            A.add(2+len(p)+(c.bit_length()+7)//8);E.append(((r,p),c))
        I=Image(Graph(S,tuple(V),tuple(B),tuple(E),nv),tuple(K),nh);finish(R,graph_wire(M,I));return I
    finally:A.close()

def clock_wire(C):
    if C.offset or C.pos or C.recent or C.buf:raise ValueError("actual completed field boundary only")
    if len(C.history)>C.keep or C.M.reset and C.fields%C.M.reset==0 and C.history:raise ValueError("actual causal clock retention")
    z=b"RGC1"+u(C.fields)+u(len(C.history))
    for q in C.history:
        z+=bytes((q.phase,))+u(q.delimiter)+(b"\0"if q.raw is None else b"\1"+blob(q.raw))
        z+=b"\0"if q.template is None else b"\1"+u(q.template)+u(len(q.captures))+b"".join(blob(v)for v in q.captures)
    return z

def clock_read(M,w,L):
    R=Code(w);C=Clock(M,L)
    try:
        if R.raw(4)!=b"RGC1":raise ValueError("actual raw graph causal clock")
        C.fields=R.uint();n=R.uint()
        if n>C.keep:raise ValueError("actual retained completed segment horizon")
        for _ in range(n):
            p,d=R.raw(1)[0],R.uint()
            if p not in (0,1)or d>len(C.D[p]):raise ValueError("actual completed segment delimiter")
            t=R.raw(1)[0]
            if t not in (0,1):raise ValueError("actual segment body tag")
            raw=R.blob()if t else None;t=R.raw(1)[0]
            if t not in (0,1):raise ValueError("actual segment parser tag")
            j=None;v=None
            if t:j=R.uint();v=tuple(R.blob()for _ in range(R.uint()))
            if raw is not None and(not C.body or len(raw)>M.segment_limit)or (j is not None)!=(raw is not None and C.parse):
                raise ValueError("actual segment body/parser retention semantics")
            if j is not None:
                L.charge(1+len(raw)*len(M.G.templates))
                a,b=M.G.parse(raw)
                if j!=a or v!=tuple(b):raise ValueError("actual completed causal parse")
            q=Segment(p,d,raw,j,v);C.A.add(q.cells);C.history.append(q)
        finish(R,clock_wire(C));return C
    except BaseException:C.close();raise

def inner_old(B):
    return B if isinstance(B,LocalReader)else B.R

def old_cp(B):
    return B.cp if isinstance(B,LocalReader)else B.M.wire()

def create_old(M,L,*,committed=None,ppm=None,fields=0,state=None):
    ext=len(M.wire())-len(M.old)
    if M.old.startswith(b"JML1"):
        if state is not None:raise ValueError("actual pure local old context state")
        return LocalReader(M.jml,L,committed=committed,ppm=ppm,fields=fields,external=ext)
    from causal_evidence_training import FixedModel
    X=FixedModel.read(M.old)
    if state is not None:
        M0=X.machine
        if type(state)is not int or not 0<=state<len(M0.group):raise ValueError("actual fixed context boundary state")
        possible={M0.initial}if not fields or M0.reset else {M0.advance(i,t,True)for i in range(len(M0.group))for t in range(3)}
        if state not in possible:raise ValueError("actual STOP transition image")
    return X.reader(L,committed=committed,ppm=ppm,fields=fields,state=state,external=ext)

def trained_wire(M,fields,ppm,role,I,C,old_state=None):
    if C.M is not M or C.fields!=fields:raise ValueError("actual same trained graph clock")
    if M.reset and fields%M.reset==0 and (I.graph.vertices or I.graph.live or I.graph.edges or I.keys or I.graph.next_id or I.next_h):
        raise ValueError("actual deterministic memory reset boundary")
    if M.old.startswith(b"JML1"):
        if old_state is not None:raise ValueError("actual pure JML no context state")
        z=b""
    else:
        if type(old_state)is not int or old_state<0:raise ValueError("actual fixed context state")
        z=u(old_state)
    return b"RGT1"+blob(M.wire())+u(fields)+z+blob(ppm)+blob(role)+blob(graph_wire(M,I))+blob(clock_wire(C))

class Reader:
    """Exact proper mixture of one strongest actual JML causal reader
    and deterministic graph tickets. Both observe actual symbol once.
    No resource failure mapped to neutral graph output.
    """
    def __init__(self,M,old_limits,graph_limits,*,route="auto",old=None,engine=None):
        self.M=M;self.L=old_limits;self.GL=graph_limits;self.poison=False;self.old=None;self.E=None
        # Supplied restored component ownership transfers to this Reader.
        try:
            self.old=create_old(M,old_limits)if old is None else old
            self.old_identity=old_cp(self.old)
            self.E=Engine(M,graph_limits,route=route)if engine is None else engine
            self.check()
        except BaseException:self.close();raise
    def check(self):
        if self.poison:raise Refused("actual raw graph language fail-stop")
        B=inner_old(self.old)
        if self.old_identity!=self.M.old or B.L is not self.L or self.E.M is not self.M or self.E.L is not self.GL or B.R.fields!=self.E.clock.fields or B.phase!=self.E.clock.phase or len(B.R.prefix)!=self.E.clock.offset or not getattr(self.old,"valid",True):
            raise ValueError("actual aligned old and graph chronology")
        self.E.ready();B.R.ready()
    def _mix(self,p,h,n):
        if not n:return p
        if not 0<=h<=n:raise ArithmeticError("actual proper graph ticket row")
        L=self.L;a=self.M.rate;return L.add(L.mul(1-a,p),L.mul(a,F(h,n)))
    def probability(self,y):
        self.check();h,n=self.E.target(y);return self._mix(self.old.probability(y),h,n)
    def law(self):
        self.check();D,n=self.E.weights();B=self.old.law()
        Q=tuple(self._mix(p,D.get(y,0),n)for y,p in enumerate(B))
        self.L.check(len(Q),sum(16+qbytes(x)for x in Q),"actual raw graph normalized output")
        if min(Q)<0 or sum(Q)!=1:raise ArithmeticError("actual proper raw graph law")
        return Q
    def observe(self,y):
        self.check();h,n=self.E.target(y)
        try:
            p=self.old.observe(y);q=self._mix(p,h,n);self.E.commit(y);self.check();return q
        except BaseException:self.poison=True;raise
    def greedy(self):
        Q=self.law();return max(range(len(Q)),key=lambda y:(Q[y],-y))
    def step(self,entropy=randbits):
        # Complete proper row before any draw; any failed draw or commit
        # is fail-stop, never silently redraw conditioned on failure.
        Q=self.law()
        try:
            y=categorical(tuple(enumerate(Q)),self.L,entropy);q=self.observe(y);return y,q
        except BaseException:self.poison=True;raise
    def generate(self,horizon,entropy=randbits):
        if type(horizon)is not int or horizon<0:raise ValueError("actual generation horizon")
        out=bytearray()
        while len(out)<horizon: # check before sampling (no hidden discarded draw)
            y,q=self.step(entropy)
            if y==STOP:return bytes(out),True
            out.append(y)
        return bytes(out),False
    def snapshot(self):
        self.check()
        B=inner_old(self.old)
        if B.R.prefix or self.E.clock.offset:raise ValueError("actual committed STOP snapshot")
        I=self.E.image();C=self.E.clock;A=Arena(self.GL)
        try:
            A.add(I.graph.cells+sum(2+len(k[1])for k,h in I.keys))
            p=B.R.P.wire();r=role_state_wire(B.R.M,self.L);s=None if isinstance(self.old,LocalReader)else self.old.snapshot()
            return trained_wire(self.M,C.fields,p,r,I,C,s)
        finally:A.close()
    @classmethod
    def restore(cls,w,old_limits,graph_limits,*,route="auto"):
        R=Code(w)
        if R.raw(4)!=b"RGT1":raise ValueError("actual trained graph language CP")
        M=Model.read(R.blob());n=R.uint();s=None if M.old.startswith(b"JML1")else R.uint();p,r,g,c=R.blob(),R.blob(),R.blob(),R.blob()
        # Actual old checkpoint bytes stored once in outer Model. ECF1
        # fixed causal state is separately restored; underlying shadows
        # exactly the same JML1 PPM+role state.
        old,n0,P,A,ReaderClass=old_decode(old_encode(M.jml,p,r,n),old_limits)
        if old!=M.jml or n0!=n or ReaderClass is not LocalReader:raise ValueError("actual same strongest JML continuation")
        C=clock_read(M,c,graph_limits);E=None
        try:
            I=graph_read(M,g,graph_limits);finish(R,trained_wire(M,n,p,r,I,C,s))
            H=Arena(graph_limits)
            try:
                H.add(I.graph.cells+sum(2+len(k[1])for k,h in I.keys))
                E=Engine(M,graph_limits,route=route,image=I,clock=C)
            finally:H.close()
            B=create_old(M,old_limits,committed=A,ppm=P,fields=n,state=s)
            return cls(M,old_limits,graph_limits,route=route,old=B,engine=E)
        except BaseException:
            if E is not None:E.close()
            else:C.close()
            raise
    def receipt(self):
        return dict(initial_bytes=len(self.M.wire()),old=self.old.receipt(),graph=self.E.receipt(),graph_limits=self.GL.receipt(),poisoned=self.poison)
    def close(self):
        self.poison=True
        if self.E is not None:self.E.close();self.E=None
        if self.old is not None:
            B=inner_old(self.old);B.R.poison=True
            if hasattr(self.old,'valid'):self.old.valid=False
            self.old=None

