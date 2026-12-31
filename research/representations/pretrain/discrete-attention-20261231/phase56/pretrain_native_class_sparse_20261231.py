"""Exact sparse gated-native substream compiler. Outside actual active
events g=0 and every base update is identity: raw law exactly base
and signed state unchanged for ANY state. General dense fallback when
this contract fails; no global temporal sparsity assumption."""
from fractions import Fraction as F
from collections import defaultdict,Counter,deque
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_class_integer_20261231 as I
import pretrain_native_class_train_20261231 as T

class Occurrences:
    """Build causal suffix-key occurrence lists for a finite offered
    key set, before target-dependent scoring. Byte strings use native
    bytes.find; general symbols use one Aho-Corasick pass."""
    def __init__(self,docs,keys,*,mode='auto',max_records=None):
        t=perf_counter();self.docs=docs;self.keys=tuple(sorted(set(tuple(w) for w in keys)));self.at={w:i for i,w in enumerate(self.keys)}
        if any(not w for w in self.keys):raise ValueError('nonempty causal keys')
        if max_records is not None and (type(max_records)is not int or max_records<0):raise ValueError('occurrence cap')
        if mode not in ('auto','bytes','automaton'):raise ValueError('index mode')
        actual_bytes=all(isinstance(d,bytes) for d in docs) and all(all(0<=x<256 for x in w) for w in self.keys)
        self.mode='bytes_find' if mode=='bytes' or mode=='auto' and actual_bytes else 'aho_corasick'
        if self.mode=='bytes_find' and not actual_bytes:raise ValueError('byte index')
        self.pos=[defaultdict(list) for w in self.keys];self.records=0;self.nodes=0;self.query_steps=0
        def put(j,d,t):
            if max_records is not None and self.records>=max_records:raise C.Limit('causal occurrence record cap')
            self.pos[j][d].append(t);self.records+=1
        if self.mode=='bytes_find':
            for j,w in enumerate(self.keys):
                q=bytes(w)
                for d,x in enumerate(docs):
                    a=0
                    while True:
                        b=x.find(q,a);self.query_steps+=1
                        if b<0:break
                        z=b+len(q)
                        if z<len(x):put(j,d,z)
                        a=b+1
        else:
            V=[{}];F0=[0];O=[[]]
            for j,w in enumerate(self.keys):
                a=0
                for b in w:
                    if b not in V[a]:V[a][b]=len(V);V.append({});F0.append(0);O.append([])
                    a=V[a][b]
                O[a].append(j)
            q=deque(V[0].values())
            while q:
                a=q.popleft()
                for b,j in V[a].items():
                    q.append(j);f=F0[a]
                    while f and b not in V[f]:f=F0[f]
                    F0[j]=V[f].get(b,0);O[j]+=O[F0[j]]
            self.nodes=len(V)
            for d,x in enumerate(docs):
                a=0
                for i,b in enumerate(x):
                    while a and b not in V[a]:a=F0[a];self.query_steps+=1
                    a=V[a].get(b,0);self.query_steps+=1
                    if i+1<len(x):
                        for j in O[a]:put(j,d,i+1)
        self.seconds=perf_counter()-t
    def union(self,keys,d):
        q=set()
        for w in keys:
            if w not in self.at:raise ValueError('gate key not in prereg offered index')
            q.update(self.pos[self.at[w]].get(d,()))
        return tuple(sorted(q))
    def report(self):return dict(mode=self.mode,keys=len(self.keys),occurrence_records=self.records,automaton_nodes=self.nodes,
        named_index_steps=self.query_steps,seconds=self.seconds)

class BitOccurrences:
    """Exact raw bit suffix matches only at byte boundaries. Uses full
    tail bytes native search + preceding partial-low-bits check."""
    def __init__(self,docs,keys,*,max_records=None):
        t=perf_counter();self.docs=docs;self.keys=tuple(sorted(set(tuple(w) for w in keys)));self.at={w:i for i,w in enumerate(self.keys)}
        if not all(isinstance(d,bytes) for d in docs) or any(not w or any(x not in (0,1) for x in w) for w in self.keys):raise ValueError('byte boundary bit key')
        self.pos=[defaultdict(list) for w in self.keys];self.records=0;self.query_steps=0
        def put(j,d,t):
            if max_records is not None and self.records>=max_records:raise C.Limit('bit occurrence record cap')
            self.pos[j][d].append(t);self.records+=1
        for j,w in enumerate(self.keys):
            k=len(w);n,r=divmod(k,8);v=0
            for b in w:v=(v<<1)|b
            pre=v>>(8*n);m=(1<<r)-1;tail=(v&((1<<(8*n))-1)).to_bytes(n,'big')
            for d,x in enumerate(docs):
                if not n:
                    for i,b in enumerate(x[:-1]):
                        self.query_steps+=1
                        if b&m==pre:put(j,d,i+1)
                    continue
                a=0
                while True:
                    i=x.find(tail,a);self.query_steps+=1
                    if i<0:break
                    p=i+n
                    if p<len(x) and (not r or i>0 and x[i-1]&m==pre):put(j,d,p)
                    a=i+1
        self.seconds=perf_counter()-t
    def union(self,keys,d):
        q=set()
        for w in keys:
            if w not in self.at:raise ValueError('bit gate key not indexed')
            q.update(self.pos[self.at[w]].get(d,()))
        return tuple(sorted(q))
    def report(self):return dict(mode='byte_boundary_bit_suffix',keys=len(self.keys),occurrence_records=self.records,named_index_steps=self.query_steps,seconds=self.seconds)

class Sparse:
    """Relative exact likelihood over actual gated substream. Outside
    events state remains identical without base query. Candidate
    operation/partition/gate edits scored on full raw law."""
    def __init__(self,bank,index):
        self.bank=bank;self.I=index
        if index.docs is not bank.docs and index.docs!=bank.docs:raise ValueError('common raw input')
        self.calls=0
    def admissible(self,m):
        return not m.gate.default and all(r==C.eye(m.C.d) for r in m.r)
    def events(self,m):
        if not self.admissible(m):raise ValueError('general dense fallback required')
        if m.A!=self.bank.A:raise ValueError('common raw alphabet')
        keys=tuple(w for w,g in m.gate.rows if g);B=tuple(m.mass_bounds(a)[1] for a in range(m.nclass));V=[]
        for d,w in enumerate(self.bank.docs):
            row=[]
            for t in self.I.union(keys,d):
                g=m.gate.value(tuple(w[max(0,t-m.gate.maxlen):t]))
                if not g:continue # shadowed by longer zero gate
                a=m.classof(w[t]);q=self.bank.get(d,t,m.masks[a]) if m.K[a] else F(1)
                row.append((t,a,q,g,B[a]))
            V.append(tuple(row))
        return tuple(V)
    def score(self,m,*,incumbent=None,max_visits=None,max_precision=None,max_exact_bits=None,prune=True):
        t=perf_counter();self.calls+=1;D=self.events(m);w=T.wire(m);old0=Counter() if incumbent is None else incumbent['raw_factors']
        oldwire=0 if incumbent is None else incumbent['wire_bytes'];bits=8*(len(w)-oldwire);n=sum(map(len,D))
        kw=dict(max_precision=max_precision,max_exact_bits=max_exact_bits)
        def comp(a):
            a=Counter(a)
            for v,z in old0.items():a[1/v]+=z
            return T.product_compare(a,bits,**kw)
        upper=None
        if prune:
            a=Counter((g*u+(1-g)*q)/q for V in D for _,_,q,g,u in V)
            upper=comp(a)
            if upper['decision'] is not None and upper['decision']<=0:return dict(complete=True,strict_gain=False,pruned=True,active_events=n,wire_bytes=len(w),delta_bits=bits,upper=upper,seconds=perf_counter()-t)
        if max_visits is not None and n>max_visits:return dict(complete=False,reason='actual active event replay cap',active_events=n,seconds=perf_counter()-t,upper=upper)
        E=I.Engine(m);F0=Counter()
        for V in D:
            s=m.state0
            for _,a,q,g,_ in V:
                p,z=E.step(s,a,q,g)
                if not p:return dict(complete=True,strict_gain=False,zero=True,active_events=n,wire_bytes=len(w),seconds=perf_counter()-t)
                f=p/q
                if f!=1:F0[f]+=1
                s=z
        z=comp(F0)
        return dict(complete=z['decision'] is not None,strict_gain=None if z['decision'] is None else z['decision']>0,pruned=False,
            raw_factors=F0,comparison=z,upper=upper,active_events=n,wire_bytes=len(w),delta_bits=bits,engine=E.report(),seconds=perf_counter()-t)
