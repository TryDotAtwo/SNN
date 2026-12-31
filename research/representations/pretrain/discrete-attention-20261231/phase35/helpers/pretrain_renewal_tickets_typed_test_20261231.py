from collections import Counter,defaultdict
from fractions import Fraction as F
from random import Random
from math import prod,gcd,lcm
from pathlib import Path
import sys,time,hashlib
from renewal_lanes import frac,total
from renewal_tickets import Decoder,B
from renewal_lane_test import ref
from direct_blocks import Cache,Typed,Kernel,Trie,peek,advance,mass
from reverse_provider import Graph,occupancy

DEN=1<<64
class Uniform:
    def reset(self):pass
    def num(self,y):return DEN//256
    def vector(self):return [DEN//256]*256
    def observe(self,y):pass

def expand(b):
    # Independent original projective -> physical law for every emitted
    # coordinate: no normalized row formula from proposed optimizer.
    if b[0]=='G':
        _,g,r=b
        for i,v in enumerate(r):
            if v:yield ('G',g,i),F(v*g.V[i],g.Vden) if g.reverse else F(v)
    elif b[0]=='T':
        _,t,u,c=b;yield ('T',t,u),c*t.live(u)
    else:
        _,f,d,p,c,q=b;yield ('S',f,d,p,q),c*q
def source(k,w):
    if k[0]=='G':
        _,g,i=k;r=[F(0)]*g.n
        r[i]=w*F(g.Vden,g.V[i]) if g.reverse else w
        return ('G',g,tuple(r))
    if k[0]=='T':
        _,t,u=k;return ('T',t,u,w/t.live(u))
    _,f,d,p,q=k;return ('S',f,d,p,w/q,q)
def reference_state(D,y):
    a,P=D.split();stat=Counter();O=defaultdict(F);O[B]+=frac(a)*F(D.base.num(y),DEN)
    for k,w in P.items():
        b=source(k,frac(w))
        z=peek(b,y,stat)
        if not z:continue
        d,A=advance(b,y,z,D.cache,0,stat)
        O[B]+=d
        for n in A:
            for s,v in expand(n):O[s]+=v
    return {k:v for k,v in O.items() if v}
def reference_vector(D):
    a,P=D.split();stat=Counter();R=[source(k,frac(w)) for k,w in P.items()]
    a=frac(a);n=D.base.vector()
    z=tuple((a*F(n[y],DEN)+sum((peek(b,y,stat) for b in R),F(0)))/D.Z for y in range(256))
    assert sum(z)==1;return z
def check_step(D,y,allvec=False,greedy=False):
    if allvec or greedy:
        V=reference_vector(D);assert V==D.exact_vector()
        if greedy:y=max(range(256),key=lambda i:V[i])
    old=reference_state(D,y);new=D.successor(y)
    assert old=={k:frac(w) for k,w in new.items()}
    S=sum(old.values());Z=D.Z;q=S/Z
    if greedy:
        j,q1=D.greedy();assert j==y and q==q1
    else:assert D.commit(y,new)==q
    keys=D.keys
    if D.D is not None and len(keys)<=D.D:
        if D.rule!='upper':
            m=ref([old[k] for k in keys],D.D,D.rule)
            assert tuple(D.physical()[k] for k in keys)==tuple(F(x,D.D) for x in m)
        assert all(D.physical()[s]>=F(*D.last_bound)*old[s]/S for s in keys)
    else:assert D.physical()=={k:v/S for k,v in old.items()}
    return q

class Description:
    def __init__(self,g,key):
        self.g=g;self.key=('test',key);self.tree=None;self.marker=bytes([g.marker])
        def f(x):
            r,d=g.start()
            for a in x[:-1]:
                if a==g.marker:return F(0)
                r=g.step(r,a);d*=g.D
            if not x:return F(1)
            if x[-1]==g.marker:return g.mass(r,d,True)
            return g.mass(g.step(r,x[-1]),d*g.D)
        self.old=f
    def build(self,cap):return self.g
class ToyTyped:
    def __init__(self,C):
        self.C=C;self.stat=Counter();self.support={97,98,33}
        rows=[[(97,1,5),(98,0,1)],[(97,0,2),(98,1,4)]];e=[2,2];h,_=occupancy(rows,e,8,[0,0])
        G=Graph(rows,e,8,h,True,33,2);Fwd=Graph(rows,e,8,h,False,33,2)
        self.d=Description(G,'reverse');self.f=Description(Fwd,'forward')
        self.trie=Trie([(b'a!',F(1,4),None),(b'a',F(1,2),self.d),(b'b!',F(1,4),None)],b'!')
        def scalar(x):return F(int(b'ab!'.startswith(x)),2)+F(int(b'ba!'.startswith(x)),2)
        self.scalar=scalar
    def plan(self,p):
        if p and p[-1:] not in b'ab!':return F(1),[]
        return F(1,2),[(0,F(1,8),b'!','T',self.trie),(1,F(1,8),b'!','G',self.f),(2,F(1,4),b'!','S',self.scalar)]
    def build(self,o,c,live):
        if o[3]=='T':return ('T',o[4],0,c)
        if o[3]=='G':return self.C.start(o[4],c,live)
        return ('S',o[4],b'!',b'',c,F(1))

def synthetic():
    R=Random(20261231);counts=Counter();ledgers={};totalsteps=0
    for D in (None,1,3,8,256):
        for rule in ('maximin','additive','upper') if D is not None else ('maximin',):
            C=Cache(1<<24);T=ToyTyped(C);K=Decoder(Uniform(),T,C,tickets=D,rule=rule,arithmetic='lanes',width=64)
            C2=Cache(1<<24);E=Kernel(Uniform(),ToyTyped(C2),C2)
            q0=q1=bound=F(1)
            for i,y in enumerate(b'abaa!baaa!b!ab!ba!xaba!!abab!'):
                prev=bound;orig=E.observe(y);qold=check_step(K,y,allvec=i in (0,3,8,15,27))
                q0*=orig;q1*=qold
                assert q1>=prev*q0
                k=len(K.keys)
                bound*=F(*K.last_bound)
                counts['observations']+=1
            # Verify rounded own-law greedy (not necessarily exact-model
            # greedy), including arbitrary output not in source alphabet.
            for i in range(8):check_step(K,0,allvec=True,greedy=True);counts['greedy']+=1
            ledgers[str(D)+'_'+rule]=K.ledger()
    return dict(counts=counts,ledgers=ledgers,status='PASS')

def actual(root):
    import joint_native as J
    from sparse_greedy import certified_support
    from physical_stream import StreamBase
    cp=Path('/tmp/asta_jointcg.b4c1uA/joint.bin').read_bytes()
    b,p=J.unpack(cp);assert hashlib.sha256(cp).hexdigest()=='d81624827683e702d5a8ab12eafc008a9441529f01248e3287fde46463568490'
    data=b'12 4 7 15 <<4*7=1> <3+7=1> <3+7+15=2> 3-7=1>'
    result={}
    def typed(cap):
        C=Cache(cap);P=J.Offers(p,root);s=certified_support(P,'JCG');assert s is not None
        return C,Typed(P,C,s)
    # Three meanings: unrounded exact, byte-ticket physical projection,
    # forced original scalar source fallback without graph/trie space.
    gold=[]
    st=time.perf_counter();C,T=typed(1<<24);E=Kernel(StreamBase(b,1),T,C);oldsetup=time.perf_counter()-st
    st=time.perf_counter()
    for y in data:gold.append(E.observe(y))
    oldout=[]
    for _ in range(8):y,q=E.greedy();oldout.append((y,q))
    basewall=time.perf_counter()-st
    result['direct_exact']=dict(setup=oldsetup,seconds=basewall,block=dict(E.stat),rank=dict(E.rank),typed=dict(T.stat),cache=dict(C.stat))
    E.base.close()
    for D,cap,rule in ((None,1<<24,'maximin'),(256,1<<24,'maximin'),(256,0,'additive')):
        C,T=typed(cap);K=Decoder(StreamBase(b,1),T,C,tickets=D,rule=rule,detailed_ledger=True)
        st=time.perf_counter();a=b1=bound=F(1);out=[]
        for i,y in enumerate(data):
            old=gold[i];q=check_step(K,y,allvec=i in (13,18,26,39))
            if D is None:assert q==old
            a*=old;b1*=q;assert b1>=bound*a
            k=len(K.keys)
            bound*=F(*K.last_bound)
        for i in range(8):
            V=K.exact_vector();y=max(range(256),key=lambda i:V[i]);q=check_step(K,y,greedy=True)
            if D is None:assert (y,q)==oldout[i]
            out.append(y)
        result[str(D)+'_'+str(cap)+'_'+rule]=dict(check_seconds=time.perf_counter()-st,generated=bytes(out).hex(),ledger=K.ledger(),observed_lower_bound=float(bound),observed_ratio=float(b1/a))
        K.base.close()
    # Matched complete unrounded versus exact physical sparse arithmetic
    # same one manufactured trace plus own 8 greedy, independently of
    # differential-test overhead. No claim about natural throughput.
    for mode in ('auto','common','lanes'):
        st=time.perf_counter();C,T=typed(1<<24);K=Decoder(StreamBase(b,1),T,C,tickets=None,arithmetic=mode);setup=time.perf_counter()-st
        st=time.perf_counter()
        D=[K.observe(y) for y in data];O=[K.greedy() for _ in range(8)]
        elapsed=time.perf_counter()-st
        assert D==gold and O==oldout
        result['timed_'+mode]=dict(setup=setup,seconds=elapsed,ledger=K.ledger())
        K.base.close()
    return dict(cp_sha=hashlib.sha256(cp).hexdigest(),raw_sha=hashlib.sha256(data).hexdigest(),raw_bytes=len(data),generated_bytes=8,result=result,status='PASS')

def active(root):
    import joint_native as J
    from sparse_greedy import certified_support
    from physical_stream import StreamBase
    cp=Path('/tmp/asta_jointcg.b4c1uA/joint.bin').read_bytes();b,p=J.unpack(cp)
    # Exactly a legal causal trigger of already frozen reverse source.
    data=b'<3+7='
    z={}
    def make():
        C=Cache(1<<24);P=J.Offers(p,root);s=certified_support(P,'JCG');assert s is not None
        return C,Typed(P,C,s)
    C,T=make();O=Kernel(StreamBase(b,1),T,C)
    old=[O.observe(y) for y in data];o=[O.greedy() for _ in range(16)]
    z['original']=dict(out=bytes(y for y,q in o).hex(),rank=dict(O.rank),block=dict(O.stat))
    O.base.close()
    for rule,D in (('maximin',None),('maximin',256),('upper',256)):
        C,T=make();K=Decoder(StreamBase(b,1),T,C,tickets=D,rule=rule,detailed_ledger=True)
        for i,y in enumerate(data):assert check_step(K,y)==old[i]
        out=[]
        for i in range(16):
            V=reference_vector(K);y=max(range(256),key=lambda j:V[j])
            q=check_step(K,y,greedy=True)
            if D is None:assert (y,q)==o[i]
            out.append(y)
        assert K.stat['candidate_cells']>16
        z[str(D)+'_'+rule]=dict(out=bytes(out).hex(),ledger=K.ledger())
        K.base.close()
    return dict(data_hex=data.hex(),cp_sha=hashlib.sha256(cp).hexdigest(),generated=16,result=z,status='PASS')

def consumers():
    # Same law, no stored rational shadow: exact return vs interval vs none.
    models=[]
    for score in ('exact','interval','none'):
        C=Cache(1<<24);models.append(Decoder(Uniform(),ToyTyped(C),C,score=score,rule='upper',width=64))
    N=0
    for y in b'zabaab!x!aba!':
        P=[k.observe(y) for k in models];lo,hi,e,Z=P[1]
        assert F(lo,Z)*F(2)**e<=P[0]<=F(hi,Z)*F(2)**e and P[2] is None
        assert all(k.weights==models[0].weights and k.Z==models[0].Z for k in models)
        N+=1
    assert models[2].A.stat['score_materialized']==0
    return dict(steps=N,score_materializations=[k.A.stat['score_materialized']for k in models],status='PASS')
