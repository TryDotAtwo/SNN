"""Exact latent dynamic-scope orbit states under actual lexical profile symmetry.
Arbitrary future allocation count, finite live labels/control and class capacities.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter,deque
from dataclasses import dataclass
import pretrain_native_fresh_lexical_20261231 as L
from pretrain_architecture_common_column_20261231 import Signature

@dataclass(frozen=True)
class Profile:
    size:int
    weights:tuple   # per-individual name probabilities for each source type
    color:object    # declared full operation effect + predicate signature
    def __post_init__(self):
        assert isinstance(self.size,int)and self.size>0
        assert all(isinstance(x,F)and x>=0 for x in self.weights)

def canonical(S):
    M={};D=[]
    for j,g,c,a in sorted(S,key=lambda x:x[0]):
        k=c,a
        if k not in M:M[k]=len(M)
        D.append((j,g,c,M[k]))
    return tuple(D)

class Names:
    def __init__(self,profiles,signature,words=None):
        self.profiles=tuple(profiles);self.signature=signature;self.A=signature.A
        assert profiles
        n=len(profiles[0].weights);assert n>0 and all(len(p.weights)==n for p in profiles)
        assert all(sum(p.size*p.weights[i]for p in profiles)==1 for i in range(n))
        self.types=n;self.words=None if words is None else tuple(tuple(V)for V in words)
        if words is not None:
            # Finite actual raw dictionary per class; all declared names.
            words=self.words
            assert len(words)==len(profiles)and all(len(w)==p.size for w,p in zip(words,profiles))
            self.cls={w:i for i,V in enumerate(words)for w in V}
            assert len(self.cls)==sum(map(len,words))
            assert all(signature.effect(w)==profiles[i].color for w,i in self.cls.items())
    @classmethod
    def partition(cls,source_weights,signature,distinguished=()):
        # Complete finite actual source law over named raw values.
        # q_i exact dictionary; include distinguished anchors as singleton.
        sources=tuple({bytes(w):F(p)for w,p in a.items()}for a in source_weights)
        assert all(sum(a.values())==1 and min(a.values(),default=0)>=0 for a in sources)
        force=set(map(bytes,distinguished));D={}
        for w in sorted(set().union(force,*(a.keys()for a in sources))):
            k=tuple(a.get(w,F(0))for a in sources),signature.effect(w),w if w in force else None
            D.setdefault(k,[]).append(w)
        P=[];W=[]
        for (v,c,f),u in D.items():P.append(Profile(len(u),v,c));W.append(tuple(u))
        return cls(P,signature,tuple(W))
    def abstract(self,state):
        assert self.words is not None
        k={};D=[]
        for j,g,w in state:
            if w not in k:k[w]=len(k)
            D.append((j,g,self.cls[w],k[w]))
        return canonical(D)
    def orbit_alloc(self,S,label,group,i):
        assert label not in {j for j,g,c,a in S}and 0<=i<self.types
        E={a:c for j,g,c,a in S};Fset={a for j,g,c,a in S if g==group};C=Counter(E.values())
        d=1-sum((self.profiles[E[a]].weights[i]for a in Fset),F(0))
        assert d>=0
        if not d:return None
        Z=defaultdict(F)
        for a,c in E.items():
            if a not in Fset:
                p=self.profiles[c].weights[i]
                if p:Z[canonical(S+((label,group,c,a),))]+=p/d
        fresh=max(E,default=-1)+1
        for c,Q in enumerate(self.profiles):
            n=Q.size-C[c];assert n>=0
            p=n*Q.weights[i]
            if p:Z[canonical(S+((label,group,c,fresh),))]+=p/d
        assert sum(Z.values(),F(0))==1
        return dict(Z)
    def concrete_alloc(self,S,label,group,i):
        assert self.words is not None and label not in {j for j,g,w in S}and 0<=i<self.types
        Fset={w for j,g,w in S if g==group};d=1-sum((self.profiles[self.cls[w]].weights[i]for w in Fset),F(0))
        assert d>=0
        if not d:return None
        Z={}
        for c,V in enumerate(self.words):
            p=self.profiles[c].weights[i]
            if p:
                for w in V:
                    if w not in Fset:Z[tuple(sorted(S+((label,group,w),),key=lambda v:v[0]))]=p/d
        assert sum(Z.values(),F(0))==1
        return Z
    def find(self,S,label):
        V=[v for v in S if v[0]==label];assert len(V)==1;return V[0]
    def alias(self,S,label,group,old,orbit):
        assert label not in {v[0]for v in S};v=self.find(S,old)
        t=S+((label,group)+v[2:],)
        return canonical(t)if orbit else tuple(sorted(t,key=lambda x:x[0]))
    def release(self,S,label,orbit):
        self.find(S,label);t=tuple(v for v in S if v[0]!=label)
        return canonical(t)if orbit else t
    def equal(self,S,a,b,orbit):
        v=self.find(S,a);w=self.find(S,b)
        return v[2:]==w[2:]
    def emit(self,S,label,op,q,orbit):
        v=self.find(S,label)
        if orbit:return self.signature.transformed(self.profiles[v[2]].color,op,q)
        return self.A.emit(q,self.signature.ops[op].apply(v[2]))
    def predicate(self,S,label,p,orbit):
        v=self.find(S,label)
        if orbit:return self.signature.test(self.profiles[v[2]].color,p)
        return self.signature.predicates[p].apply(v[2])

class Program:
    """Finite controller may loop, no fixed total allocation count.
    Only declared equivariant instructions, no arbitrary hidden-word oracle."""
    def __init__(self,code,start=0):
        self.code=tuple(code);self.start=start;n=len(code);assert 0<=start<n
        for u in code:
            z=u[0]
            if z=='stop':assert len(u)==1;D=()
            elif z=='alloc':
                assert len(u)==6 # label,group,type,dst,unavailable dst or None
                D=(u[4],)if u[5] is None else (u[4],u[5])
            elif z in ('alias','release','emit','literal'):
                D=(u[-1],)
            elif z in ('eq','pred'):D=u[-2:]
            elif z=='choice':
                assert all(isinstance(p,F)and p>=0 for p,v in u[1])and sum(p for p,v in u[1])==1
                D=tuple(v for p,v in u[1])
            else:raise ValueError('instruction')
            assert all(isinstance(v,int)and 0<=v<n for v in D)
    def step(self,M,U,orbit):
        pc,S,q=U;x=self.code[pc];z=x[0]
        def one(v,t=S,r=q):return {(v,t,r):F(1)}
        if z=='stop':return {}
        if z=='alloc':
            j,g,i,d,u=x[1:]
            D=M.orbit_alloc(S,j,g,i)if orbit else M.concrete_alloc(S,j,g,i)
            if D is None:
                if u is None:return None
                return one(u)
            return {(d,t,q):p for t,p in D.items()}
        if z=='alias':return one(x[4],M.alias(S,x[1],x[2],x[3],orbit))
        if z=='release':return one(x[2],M.release(S,x[1],orbit))
        if z=='emit':return one(x[3],S,M.emit(S,x[1],x[2],q,orbit))
        if z=='literal':return one(x[2],S,M.A.emit(q,x[1]))
        if z=='eq':return one(x[3]if M.equal(S,x[1],x[2],orbit)else x[4])
        if z=='pred':return one(x[3]if M.predicate(S,x[1],x[2],orbit)else x[4])
        assert z=='choice'
        D=defaultdict(F)
        for p,v in x[1]:
            if p:D[v,S,q]+=p
        return dict(D)

def compile_program(M,P,mode='auto',initial=(),max_states=None,max_scc=None):
    assert mode in ('auto','orbit','concrete')
    if mode=='auto':mode='orbit'if M.words is None or any(p.size>1 for p in M.profiles)else 'concrete'
    orbit=mode=='orbit'
    # Initial state is concrete if actual dictionary supplied; otherwise
    # explicit already abstract profile state. Default empty both.
    S=M.abstract(initial)if orbit and M.words is not None else canonical(initial)if orbit else tuple(initial)
    assert max_states is None or max_states>=1
    assert len({v[0]for v in S})==len(S)
    if orbit:
        E={}
        for j,g,c,a in S:
            assert isinstance(c,int)and 0<=c<len(M.profiles)
            assert a not in E or E[a]==c;E[a]=c
        assert all(n<=M.profiles[c].size for c,n in Counter(E.values()).items())
    else:
        assert M.words is not None and all(w in M.cls for j,g,w in S)
        S=tuple(sorted(S,key=lambda v:v[0]))
    Q=[(P.start,S,M.A.start)];idx={Q[0]:0};R=[];stop=[];nedge=0
    try:
        for U in Q:
            pc,S,q=U;D=P.step(M,U,orbit)
            if D is None:return dict(status='unavailable',mode=mode,states=len(Q))
            f=P.code[pc][0]=='stop';assert sum(D.values(),F(0))==int(not f)
            A=defaultdict(F)
            for v,w in D.items():
                if not w:continue
                if v not in idx:
                    if max_states is not None and len(Q)>=max_states:raise L.Limit('program state cap')
                    idx[v]=len(Q);Q.append(v)
                A[idx[v]]+=w
            R.append(dict(A));stop.append(F(f));nedge+=len(A)
        # Finite reachable chain a.s. stops iff every reachable state can
        # reach actual positive STOP (no hidden terminal renormalization).
        rev=[[]for _ in Q]
        for i,A in enumerate(R):
            for j,p in A.items():
                if p:rev[j].append(i)
        good={i for i,s in enumerate(stop)if s};todo=list(good)
        while todo:
            for j in rev[todo.pop()]:
                if j not in good:good.add(j);todo.append(j)
        if len(good)!=len(Q):return dict(status='nonproper',mode=mode,states=len(Q),nonproductive=len(Q)-len(good))
        I=[F(i==0)for i in range(len(Q))];V,k=L.visits(I,R,stop,max_scc);O=defaultdict(F)
        for U,w,s in zip(Q,V,stop):
            if s:O[U[2]]+=w*s
        assert sum(O.values(),F(0))==1
        return dict(status='exact',mode=mode,output=dict(O),reward=M.A.score(O),states=len(Q),edges=nedge,max_scc=k,profile_classes=len(M.profiles))
    except L.Limit as e:return dict(status='unresolved',mode=mode,reason=str(e),states=len(Q),edges=nedge)

if __name__=='__main__':
    from pretrain_architecture_common_column_20261231 import RewardObserver,Signature,identity
    from time import perf_counter
    import random,json
    A=RewardObserver({('prefix',b'1'):F(1),('stop',b'10'):F(2),('prefix',b'0'):F(-1)})
    S=Signature(A,(identity(),))
    # Program uses cross-scope alias and allocation, equality test; emits
    # actual selected spelling too (observer ignores all names in this family).
    P=Program((
    ('alloc',0,0,0,1,None),
    ('alloc',1,1,1,2,None),
    ('eq',0,1,3,4),
    ('literal',b'1',5),
    ('literal',b'0',5),
    ('alias',2,0,1,6),
    ('alloc',3,0,0,7,None),
    ('emit',3,0,8),
    ('release',0,9),('release',1,10),('release',2,11),('release',3,12),
    ('choice',((F(1,3),0),(F(2,3),13))),
    ('stop',)
    ))
    D=Program(P.code[:12]+(('stop',),))
    # Test class structure and concrete vs orbit.
    R=random.Random(7);checks=0
    for n in range(3,9):
        W=[bytes([65+i])for i in range(n)]
        p=[1+i%2 for i in range(n)];q=[2-i%2 for i in range(n)]
        M=Names.partition([{w:F(z,sum(p))for w,z in zip(W,p)},{w:F(z,sum(q))for w,z in zip(W,q)}],S)
        for i in range(40):
            z=tuple((j,R.randrange(3),R.choice(W))for j in range(R.randrange(1,5)))
            C=M.abstract(z)
            g=R.randrange(3);t=R.randrange(2)
            X=M.concrete_alloc(z,9,g,t);Y=M.orbit_alloc(C,9,g,t)
            if X is None:assert Y is None
            else:
                Z=defaultdict(F)
                for z2,m in X.items():Z[M.abstract(z2)]+=m
                assert Z==Y
            j=R.choice(z)[0]
            assert M.abstract(M.release(z,j,False))==M.release(C,j,True)
            assert M.abstract(M.alias(z,9,g,j,False))==M.alias(C,9,g,j,True)
            assert all(M.emit(z,j,0,k,False)==M.emit(C,j,0,k,True)for k in range(A.n))
            checks+=4
        if n==3:
            Q=Program((('alloc',0,0,0,1,None),('emit',0,0,2),('release',0,3),('choice',((F(1,3),0),(F(2,3),4))),('stop',)))
            x=compile_program(M,Q,'orbit');y=compile_program(M,Q,'concrete')
            assert x['status']==y['status']=='exact' and x['output']==y['output'];checks+=1
            print('loop',n,x['states'],y['states'],x['reward'])
        x=compile_program(M,D,'auto');y=compile_program(M,D,'concrete')
        assert x['status']==y['status']=='exact' and x['output']==y['output'];checks+=1
    # uniform 12 name corpus-free case with same observer effect.
    n=12;W=[bytes([65+i])for i in range(n)]
    t=perf_counter();M=Names.partition([{w:F(1,n)for w in W}]*2,S);prep=perf_counter()-t
    assert len(M.profiles)==1
    T=[]
    for mode in ('concrete','orbit','auto'):
        t=perf_counter();d=compile_program(M,D,mode);dt=perf_counter()-t;assert d['status']=='exact';T.append((d,dt))
    assert all(d['output']==T[0][0]['output']for d,dt in T)
    N=Names(M.profiles,S);z=compile_program(N,D,'auto');assert z['output']==T[0][0]['output'];checks+=2
    assert compile_program(N,D,max_states=1)['status']=='unresolved';checks+=1
    # nonproductive loop and zero support
    Q=Program((('choice',((F(1),0),)),))
    assert compile_program(M,Q)['status']=='nonproper';checks+=1
    W=[b'A'];m=Names.partition([{b'A':F(1)}]*2,S)
    Q=Program((('alloc',0,0,0,1,None),('alloc',1,0,1,2,3),('stop',),('literal',b'0',2)))
    assert compile_program(m,Q)['status']=='exact' and compile_program(m,Q)['reward']==-1;checks+=1
    Q=Program((('alloc',0,0,0,1,None),('alloc',1,0,1,2,None),('stop',)))
    assert compile_program(m,Q)['status']=='unavailable';checks+=1
    # Distinct observers and predicates, and explicit distinguished anchor.
    from pretrain_architecture_common_column_20261231 import Predicate
    p=Predicate(0,(tuple(1 if x in b'AB' else 2 for x in range(256)),(1,)*256,(2,)*256),frozenset({1}))
    s=Signature(A,(identity(),),(p,))
    W=[b'A',b'B',b'C',b'D']
    m=Names.partition([{w:F(1,4)for w in W}],s,(b'A',))
    assert len(m.profiles)==3
    Q=Program((('alloc',0,0,0,1,None),('pred',0,0,2,3),('literal',b'1',4),('literal',b'0',4),('stop',)))
    u=compile_program(m,Q,'orbit');v=compile_program(m,Q,'concrete')
    assert u['output']==v['output']and u['reward']==0;checks+=1
    print(json.dumps(dict(checks=checks,prep=prep,results=[dict(mode=d['mode'],states=d['states'],edges=d['edges'],seconds=dt,reward=str(d['reward']),output={str(k):str(v)for k,v in d['output'].items()})for d,dt in T])))
