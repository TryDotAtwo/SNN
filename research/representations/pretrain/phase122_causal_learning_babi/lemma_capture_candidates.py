"""Unlabelled token corpus + given lemma inventory: exact finite CTR1 seeds.

No paired inflection labels or gold slots. Candidate support is merely actual
corpus membership of executable outputs on distinct supplied lemma inputs.
One-hole template x=p·m·s -> q·m·t, arbitrary variable capture length.
Actual physical UTF-8 byte cap, candidate generation on caller-declared
symbol units (Unicode scalar strings by default, bytes optional).

Group input schemas (p,s) with >=2 distinct eligible lemma values. For a
schema at most one lemma has empty middle. Every template supported by >=2
lemma outputs has at least one nonempty witness, so empty-middle corpus-wide
Cartesian enumeration unnecessary. More generally omit at most ONE eligible
lemma witness; every 2-support set meets remaining witnesses. Actual requested
middle occurrence index over distinct raw token types; if postings fit named
resources, omit largest measured witness cost, else stream all nonempty
witnesses. Verify full corpus membership over all eligible lemmas; canonical
first processed supporting lemma yields unique candidate without storing all
rejected maps. Exact admitted one-hole/support/code class, not all grammar.
"""
from dataclasses import dataclass
from collections import defaultdict,deque,Counter
from bisect import bisect_left
from time import perf_counter
from fractions import Fraction as F
from capture_rewrite import Template
from reward_transducer_search import Meter,Refuse

def raw(x):return x.encode('utf-8')if isinstance(x,str)else bytes(x)

def symbols(x,unicode=True):
    if unicode:return x if isinstance(x,str)else bytes(x).decode('utf-8','strict')
    return raw(x)

@dataclass(frozen=True)
class Schema:
    prefix:object
    suffix:object
    members:tuple # (lemma index, middle in same symbol units)
    @property
    def literal_bytes(self):return len(raw(self.prefix))+len(raw(self.suffix))

@dataclass(frozen=True)
class Candidate:
    template:Template
    schema:int
    support:tuple # (provided lemma id, actual raw word type id), NOT gold
    available:tuple # all supplied lemma IDs with nonempty operation output
    mass:int       # sum observed token counts of distinct generated support words
    @property
    def wire(self):return self.template.wire()
    def run(self,x):return self.template.output(raw(x))

class AC:
    """Requested nonempty exact middle substring occurrence index; no
    duplicated failure-output vectors (terminal chain links instead)."""
    def __init__(self,patterns,C):
        self.P=tuple(patterns);self.E=[{}];self.term=[-1];self.fail=[0];self.link=[-1];self.depth=[0]
        for j,p in enumerate(self.P):
            if not p:raise ValueError('nonempty middle')
            q=0
            for a in p:
                C.charge()
                if a not in self.E[q]:
                    C.charge(0,5*(len(self.E)+1));self.E[q][a]=len(self.E);self.E.append({});self.term.append(-1);self.fail.append(0);self.link.append(-1);self.depth.append(self.depth[q]+1)
                q=self.E[q][a]
            if self.term[q]!=-1:raise ValueError('duplicate middle')
            self.term[q]=j
        Q=deque(self.E[0].values());self.outputs=[0]*len(self.E);self.maxout=0
        for q in Q:self.outputs[q]=int(self.term[q]>=0);self.maxout=max(self.maxout,self.outputs[q])
        while Q:
            q=Q.popleft();C.charge()
            for a,r in self.E[q].items():
                f=self.fail[q]
                while f and a not in self.E[f]:C.charge();f=self.fail[f]
                f=self.E[f].get(a,0);self.fail[r]=f;self.link[r]=f if self.term[f]>=0 else self.link[f];self.outputs[r]=int(self.term[r]>=0)+self.outputs[f];self.maxout=max(self.maxout,self.outputs[r]);Q.append(r)
        self.records=6*len(self.E)
    def scan(self,W,C):
        for j,w in enumerate(W):
            q=0
            for e,a in enumerate(w):
                C.charge()
                while q and a not in self.E[q]:C.charge();q=self.fail[q]
                q=self.E[q].get(a,0);p=q if self.term[q]>=0 else self.link[q]
                while p>=0:
                    C.charge();k=self.term[p];assert k>=0;yield k,j,e+1-len(self.P[k]);p=self.link[p]

class Miner:
    def __init__(self,lemmas,words,counts,byte_cap,work,records,seconds=None,unicode=True):
        self.L=tuple(symbols(x,unicode)for x in lemmas);self.W=tuple(symbols(x,unicode)for x in words);self.counts=tuple(map(int,counts));self.cap=int(byte_cap);self.C=Meter(work,records,seconds);self.unicode=unicode
        if any(not x for x in self.L+self.W)or len(set(self.L))!=len(self.L)or len(set(self.W))!=len(self.W)or len(self.W)!=len(self.counts)or any(n<=0 for n in self.counts)or self.cap<0:raise ValueError('unique nonempty lemma/token inventory')
        self.wid={w:i for i,w in enumerate(self.W)};self.wbytes=tuple(len(raw(w))for w in self.W);self.schemas=();self.stats=Counter();self.ready=False
    def prepare(self):
        C=self.C;A=defaultdict(list);n=0
        # Native input prefix/suffix grouping, actual literal cap. We keep
        # every possible schema in offered one-hole class, no similarity cutoff.
        for i,x in enumerate(self.L):
            for a in range(len(x)+1):
                p=x[:a];b0=len(raw(p))
                if b0+10>self.cap:break
                for b in range(a,len(x)+1):
                    C.charge();s=x[b:]
                    if b0+len(raw(s))+10>self.cap:continue
                    k=p,s
                    if k not in A:C.charge(0,len(A)+n+1)
                    A[k].append((i,x[a:b]));n+=1
        self.schemas=tuple(Schema(p,s,tuple(R))for(p,s),R in sorted(A.items())if len(R)>=2);self.stats['input_schema_records']=n;self.stats['input_schemas']=len(self.schemas)
        M=defaultdict(list)
        for j,F0 in enumerate(self.schemas):
            for l,m in F0.members:
                if m:M[m].append((j,l))
        self.patterns=tuple(sorted(M));self.refs={i:tuple(M[m])for i,m in enumerate(self.patterns)};self.midid={m:i for i,m in enumerate(self.patterns)}
        self.A=AC(self.patterns,C);self.retained=sum(len(s.members)+1 for s in self.schemas)+sum(map(len,self.refs.values()))+self.A.records
        C.charge(0,self.retained);self.stats['requested_middles']=len(self.patterns);self.stats['schema_middle_refs']=sum(map(len,self.refs.values()));self.ready=True
    def actual(self,j,l,q,t,processed):
        S=self.schemas[j];T=Template((raw(S.prefix),raw(S.suffix)),((0,raw(q)),(1,0),(0,raw(t))))
        if len(T.wire())>self.cap:return None
        A=[];K=[];first=None;mass=0
        for k,m in S.members:
            self.C.charge();y=q+m+t
            if not y:continue
            A.append(k);w=self.wid.get(y)
            if w is None:continue
            K.append((k,w));mass+=self.counts[w]
            if k in processed and (first is None or k<first):first=k
        # Deterministic one-hole captures are injective for distinct lemmas
        # with given anchors; observed token IDs distinct inside one template.
        if len(K)<2 or first!=l:return None
        assert len({w for k,w in K})==len(K)
        return Candidate(T,j,tuple(K),tuple(A),mass)
    def offer(self,route='auto'):
        """Streaming exact finite candidate iterator. Status complete only
        if all source generation exhausted. Runtime named caps/refusal;
        postings plan derived by actual automaton max output chain size.
        `route='stream'` avoids preparatory posting allocation; exact
        canonical first witness across all nonempty processed lemmas.
        """
        C=self.C;self.status=dict(complete=False,reason='not started',candidates=0)
        if route not in ('auto','store','stream'):raise ValueError('route')
        try:
            if not self.ready:self.prepare()
            ub=sum(map(len,self.W))*self.A.maxout;store=route=='store'or route=='auto'and self.retained+ub<=C.records
            if route=='store'and self.retained+ub>C.records:raise Refuse('postings plan')
            selected={j:{k for k,m in S.members if m}for j,S in enumerate(self.schemas)}
            if store:
                P=[[]for _ in self.patterns];n=0
                for mid,w,p in self.A.scan(self.W,C):
                    C.charge(0,self.retained+n+1);P[mid].append((w,p));n+=1
                # Actual posting counts under physical output literal cap.
                # Omit one most expensive witness unless empty already absent.
                for j,S in enumerate(self.schemas):
                    if any(not m for k,m in S.members):continue
                    cost=[];base=self.cap-10-S.literal_bytes
                    for k,m in S.members:
                        limit=base+len(raw(m));z=sum(self.wbytes[w]<=limit for w,p in P[self.midid[m]]);C.charge(len(P[self.midid[m]]));cost.append((z,k))
                    if cost:selected[j].remove(max(cost)[1])
                self.stats['postings']=n;self.stats['omitted_nonempty_witnesses']=sum(sum(bool(m)for k,m in S.members)-len(selected[j])for j,S in enumerate(self.schemas))
                def events():
                    for mid,R in enumerate(P):
                        for w,p in R:yield mid,w,p
            else:
                def events():yield from self.A.scan(self.W,C)
                self.stats['omitted_nonempty_witnesses']=0
            self.status['route']='store'if store else'stream';self.status['postings_upper']=ub
            for mid,w,p in events():
                m=self.patterns[mid];q=self.W[w][:p];t=self.W[w][p+len(m):]
                for j,k in self.refs[mid]:
                    C.charge();self.stats['witness_occurrences']+=1
                    if k not in selected[j]:continue
                    if self.schemas[j].literal_bytes+len(raw(q))+len(raw(t))+10>self.cap:continue
                    X=self.actual(j,k,q,t,selected[j])
                    if X is not None:self.status['candidates']+=1;yield X
            self.status.update(complete=True,reason='finite physical one-hole >=2 observed support class')
        except Refuse:self.status['reason']='named refusal; unresolved candidate space'
        self.status.update(work=C.work,peak_named=C.peak,stats=dict(self.stats))
