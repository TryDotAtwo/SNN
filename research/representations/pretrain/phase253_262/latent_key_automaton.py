"""Exact tied discrete automaton classifier learning over actual raw cells.

Train arbitrary finite Moore state/operation structure. An actual raw
feature trie records shared automaton transition uses; tied edits affect
only the dirty descendant path union until exact state coalescence.
Changed terminal latent class IDs feed latent_join_keys.State/JointState
all-use counts (and joint class head). Neutral state clones preserve
every input law before learned incoming/final/outgoing edits. Physical
Machine code uses exact row-default price, reachable-state removal and
all-string Moore bisimulation. No universal cheap DFA identification.
"""
from dataclasses import dataclass,field
from collections import defaultdict,Counter,deque
from heapq import heappush,heappop
from fractions import Fraction as F
from types import MappingProxyType
from learned_span_operations import Operation,Expr,Machine,Row,Transition
from causal_native_package import u,Reader as Code,finish
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


@dataclass(frozen=True)
class CellRow:
    default:int
    overrides:tuple=()
    D:object=field(init=False,repr=False,compare=False,hash=False)
    def __post_init__(self):
        D=tuple(self.overrides)
        if type(self.default)is not int or self.default<0 or len({b for b,q in D})!=len(D)or any(type(b)is not int or not 0<=b<256 or type(q)is not int or q<0 for b,q in D):
            raise ValueError('actual finite deterministic transition row')
        object.__setattr__(self,'overrides',tuple(sorted((b,q)for b,q in D if q!=self.default)))
        object.__setattr__(self,'D',MappingProxyType(dict(self.overrides)))
    def step(self,b):return self.D.get(b,self.default)
    def dense(self):return tuple(self.D.get(b,self.default)for b in range(256))
    @classmethod
    def best(cls,values):
        """Exact physical decision over default vs sparse overrides,
        actual ULEB state IDs. A default absent from actual destinations
        cannot win: selecting any used d removes ≥one larger override.
        """
        V=tuple(values)
        if len(V)!=256:raise ValueError('actual complete byte alphabet row')
        C=Counter(V);best=None
        all_cost=sum(1+len(Transition(q,b'').wire())for q in V)
        for d,n in C.items():
            # Row includes default Transition, final label blob (same
            # all choices), override count ULEB, actual bytes+transitions.
            c=len(Transition(d,b'').wire())+len(u(256-n))+all_cost-n*(1+len(Transition(d,b'').wire()))
            if best is None or (c,d)<best:best=c,d
        d=best[1];return cls(d,tuple((b,q)for b,q in enumerate(V)if q!=d))


@dataclass(frozen=True)
class DFA:
    rows:tuple
    labels:tuple
    def __post_init__(self):
        R=tuple(self.rows);C=tuple(self.labels);n=len(R)
        if not n or len(C)!=n or any(type(x)is not int or x<0 for x in C)or any(not isinstance(r,CellRow)or r.default>=n or any(q>=n for b,q in r.overrides)for r in R):
            raise ValueError('actual finite Moore latent key program')
        object.__setattr__(self,'rows',R);object.__setattr__(self,'labels',C)
    @classmethod
    def constant(cls,c=0):return cls((CellRow(0),),(c,))
    def step(self,q,b):return self.rows[q].step(b)
    def apply(self,w):
        q=0
        for b in w:q=self.step(q,b)
        return self.labels[q]
    @classmethod
    def from_operation(cls,o):
        if not isinstance(o,Operation)or o.arity!=1:raise Refused('actual unary Moore classifier required')
        e=o.expr
        def label(w):
            R=Code(w);c=R.uint();finish(R,u(c));return c
        if e.kind==1:return cls.constant(label(e.args[0]))
        if e.kind!=4 or e.args[0]!=Expr.arg():raise Refused('actual Moore transducer structure not pure classifier')
        M=e.args[1]
        if any(r.default.emit!=b''or any(t.emit!=b''for b,t in r.overrides)for r in M.rows):raise Refused('actual emitted byte transducer not Moore classifier')
        return cls(tuple(CellRow(r.default.q,tuple((b,t.q)for b,t in r.overrides))for r in M.rows),tuple(label(r.final)for r in M.rows))
    def changed(self,edges=(),finals=()):
        R=list(self.rows);C=list(self.labels);D=defaultdict(dict);n=len(R)
        for (q,b),v in edges:
            if type(q)is not int or type(b)is not int or type(v)is not int or not 0<=q<n or not 0<=b<256 or not 0<=v<n:raise ValueError('actual tied transition cell edit')
            D[q][b]=v
        for q,H in D.items():
            V=list(R[q].dense())
            for b,v in H.items():V[b]=v
            R[q]=CellRow.best(V)
        for q,c in finals:
            if type(q)is not int or not 0<=q<n or type(c)is not int or c<0:raise ValueError('actual final class cell')
            C[q]=c
        return DFA(tuple(R),tuple(C))
    def clone(self,q,redirects,*,label=None,copy_row=None):
        """Exact neutral architecture birth before learned changes:
        clone original row/final and redirect any selected tied
        incoming cells formerly pointing q. Quotient q'->q preserves
        EVERY raw input string, including repeated/self-loop use.
        Optional learned final/outgoing changes then actual replay.
        """
        n=len(self.rows)
        if type(q)is not int or not 0<=q<n:raise ValueError('actual cloned state')
        R=tuple(dict.fromkeys(redirects))
        if any(self.step(v,b)!=q for v,b in R):raise ValueError('actual incoming physical transition cohort')
        A=DFA(self.rows+(self.rows[q],),self.labels+(self.labels[q],))
        A=A.changed(tuple(((v,b),n)for v,b in R))
        if copy_row is not None:
            if type(copy_row)is not int or not 0<=copy_row<n:raise ValueError('actual learned outgoing row source')
            A=DFA(A.rows[:-1]+(self.rows[copy_row],),A.labels)
        if label is not None:A=A.changed(finals=((n,label),))
        return A
    def minimize(self,L,W):
        """Exact reachable Moore bisimulation on FULL 256-byte
        alphabet. Actual state ordering not claimed global min ULEB.
        """
        n=len(self.rows);A=Arena(L)
        try:
            A.add(2*n);Q=[0];I={0}
            for q in Q:
                for v in set(self.rows[q].dense()):
                    W.charge(1,kind='actual reachable Moore states')
                    if v not in I:I.add(v);Q.append(v)
            # Compact reachability quotient, actual full-byte rows.
            J={q:i for i,q in enumerate(Q)};A.add(256*len(Q))
            R=tuple(tuple(J[v]for v in self.rows[q].dense())for q in Q);C=tuple(self.labels[q]for q in Q)
            D={};B=tuple(D.setdefault(c,len(D))for c in C)
            while True:
                D={};Z=[]
                for c,r in zip(C,R):
                    W.charge(256,kind='actual full-string Moore refinement')
                    Z.append(D.setdefault((c,tuple(B[v]for v in r)),len(D)))
                Z=tuple(Z)
                if Z==B:break
                B=Z
            V={}
            for i,b in enumerate(B):V.setdefault(b,i)
            # Root-first canonical quotient by actual byte order.
            Q=[B[0]];I={B[0]:0}
            for b in Q:
                for z in R[V[b]]:
                    v=B[z]
                    if v not in I:I[v]=len(Q);Q.append(v)
            R0=tuple(CellRow.best(tuple(I[B[v]]for v in R[V[b]]))for b in Q);C0=tuple(C[V[b]]for b in Q)
            return DFA(R0,C0)
        finally:A.close()
    def operation(self,L,W,*,compact=True):
        A=self.minimize(L,W)if compact else self
        if len(A.rows)==1:return Operation(1,Expr.lit(u(A.labels[0])))
        R=[]
        for r,c in zip(A.rows,A.labels):
            V=CellRow.best(r.dense());R.append(Row(Transition(V.default,b''),tuple((b,Transition(q,b''))for b,q in V.overrides),u(c)))
        return Operation(1,Expr.trans(Expr.arg(),Machine(tuple(R))))


@dataclass(frozen=True)
class Trial:
    owner:object
    epoch:int
    model:DFA
    changed:tuple # actual prefix node,state
    edits:tuple # actual terminal feature cell -> new class
    stats:dict


class Chart:
    """One physical automaton (possibly shared across input/query
    panels) and actual immutable raw feature strings. Terminal cell IDs
    are actual physical group/raw bytes, no answer labels in trie.
    """
    def __init__(self,cells,model,L,W):
        self.cells=tuple(sorted(set(cells)));self.model=model;self.L=L;self.W=W;self.A=Arena(L);self.epoch=0
        if not isinstance(model,DFA)or any(type(g)is not int or g<0 or type(w)is not bytes for g,w in self.cells):raise ValueError('actual finite raw feature trie')
        self.children=[{}];self.parent=[-1];self.byte=[-1];self.terminal=[[]]
        self.states=[];self.uses=defaultdict(set);self.by_state=defaultdict(set)
        try:
            self.A.add(5)
            for c in self.cells:
                p=0
                for b in c[1]:
                    W.charge(1,kind='actual shared raw classifier prefix trie')
                    q=self.children[p].get(b)
                    if q is None:
                        q=len(self.parent);self.A.add(6);self.children[p][b]=q;self.children.append({});self.parent.append(p);self.byte.append(b);self.terminal.append([])
                    p=q
                self.A.add(1);self.terminal[p].append(c)
            self.A.add(3*len(self.parent))
            for i,(p,b)in enumerate(zip(self.parent,self.byte)):
                q=0 if i==0 else model.step(self.states[p],b);self.states.append(q)
                self.by_state[q].add(i)
                if i:self.uses[self.states[p],b].add(i)
            self.A.add(2*(len(self.uses)+len(self.by_state)))
        except BaseException:self.close();raise
    def close(self):
        self.children.clear();self.parent.clear();self.byte.clear();self.terminal.clear();self.states.clear();self.uses.clear();self.by_state.clear();self.A.close()
    def labels(self):
        Q={}
        for i,C in enumerate(self.terminal):
            c=self.model.labels[self.states[i]]
            if c:
                for w in C:Q[w]=c
        return Q
    def trial(self,new):
        if not isinstance(new,DFA):raise ValueError('actual finite classifier replacement')
        old=self.model;L=self.L;W=self.W;A=Arena(L);J={};dirty=set();todo=[];term=set();full=len(new.rows)<len(old.rows)
        def mark(i):
            if i not in dirty:A.add(2);dirty.add(i);heappush(todo,i)
        try:
            if not full:
                for (q,b),I in self.uses.items():
                    W.charge(1,kind='actual tied classifier transition uses')
                    if old.step(q,b)!=new.step(q,b):
                        for i in I:mark(i)
                full=len(dirty)==len(self.states)-1
            if full:
                A.add(len(self.states));S=[0]
                for i in range(1,len(self.states)):
                    W.charge(1,kind='actual full classifier prefix fallback');S.append(new.step(S[self.parent[i]],self.byte[i]))
                    if S[i]!=self.states[i]:A.add(2);J[i]=S[i]
                touched=len(self.states)
            else:
                touched=0
                while todo:
                    i=heappop(todo);dirty.remove(i);A.drop(2);touched+=1;W.charge(1,kind='actual dirty classifier prefix')
                    p=self.parent[i];q=new.step(J.get(p,self.states[p]),self.byte[i])
                    if q!=self.states[i]:
                        A.add(2);J[i]=q
                        for j in self.children[i].values():mark(j)
            # Final output changes affect terminal nodes even if state
            # unchanged. Dirty state changes propagate exact class edit.
            for i in J:
                if self.terminal[i]:term.add(i)
            for q,I in self.by_state.items():
                if q>=len(new.labels)or old.labels[q]!=new.labels[q]:
                    for i in I:
                        W.charge(1,kind='actual changed final output uses')
                        if self.terminal[i]:term.add(i)
            E={}
            for i in sorted(term):
                q=J.get(i,self.states[i]);c=new.labels[q]
                if c!=old.labels[self.states[i]]:
                    for w in self.terminal[i]:A.add(2);E[w]=c
            return Trial(self,self.epoch,new,tuple(sorted(J.items())),tuple(sorted(E.items())),dict(full=full,prefixes=touched,changed_states=len(J),changed_keys=len(E)))
        finally:A.close() # returned immutable trial payload caller-owned
    def check(self,T):
        if T.owner is not self or T.epoch!=self.epoch:raise ValueError('same actual classifier epoch')
    def commit(self,T):
        """After caller full physical decoded authority. Prepare actual
        new affected index keys before mutation. Retained edge count
        unchanged; charge only new indexed bucket records.
        """
        self.check(T);J=dict(T.changed);U=defaultdict(lambda:[set(),set()]);V=defaultdict(lambda:[set(),set()])
        for i,q in T.changed:
            a=self.states[i];V[a][0].add(i);V[q][1].add(i)
            for b,j in self.children[i].items():U[a,b][0].add(j);U[q,b][1].add(j)
        du=sum(2*(int(bool((self.uses.get(k,set())-a)|b))-int(k in self.uses))for k,(a,b)in U.items())
        dv=sum(2*(int(bool((self.by_state.get(k,set())-a)|b))-int(k in self.by_state))for k,(a,b)in V.items())
        d=du+dv
        if d>0:self.A.add(d)
        for D,R in ((self.uses,U),(self.by_state,V)):
            for k,(a,b)in R.items():
                Z=D.get(k,set());Z.difference_update(a);Z.update(b)
                if Z:D[k]=Z
                else:D.pop(k,None)
        for i,q in T.changed:self.states[i]=q
        if d<0:self.A.drop(-d)
        self.model=T.model;self.epoch+=1
    def terminal_offers(self,desired,gradient=None):
        """Endogenous finite state birth/final edit from actual desired
        feature class proposal (query/answer contrast, not hidden labels).
        Group all physically tied incoming cells with evidence for same
        new class; clone then change final output. Individual cohorts
        still offered even if linked contrast uncertain. Full source
        trial required because earlier uses/suffixes can change.
        """
        A=self.model;D=dict(desired);G={}if gradient is None else dict(gradient);H=defaultdict(Counter);K=defaultdict(lambda:defaultdict(Counter));B0=defaultdict(lambda:defaultdict(list))
        for i,C in enumerate(self.terminal):
            q=self.states[i]
            for c in C:
                v=D.get(c,0)
                if type(v)is not int or v<0:raise ValueError('actual desired class proposal')
                H[q][v]+=1
                if i:
                    e=self.states[self.parent[i]],self.byte[i];K[q][e][v]+=1
                    if c in G:B0[q][e].append(tuple(map(F,G[c])))
        seen=set()
        def emit(z):
            if z not in seen:seen.add(z);return z
        for q,C in H.items():
            for c in C:
                if c==A.labels[q]:continue
                z=emit(A.changed(finals=((q,c),)))
                if z is not None:yield z
                E=tuple(e for e,F0 in K[q].items()if F0[c]>0);S=tuple(e for e,F0 in K[q].items()if F0[c]>=max(F0.values(),default=0)and F0[c]>0)
                for e in E:
                    z=emit(A.clone(q,(e,),label=c))
                    if z is not None:yield z
                Q=()
                if c in (0,1)and A.labels[q] in (0,1):
                    d=2*(c-A.labels[q]);Q=tuple(e for e,T in B0[q].items()if sum(d*(l if d>0 else h)for l,h in T)>0)
                for B in (Q,S,E):
                    if B:
                        z=emit(A.clone(q,B,label=c))
                        if z is not None:yield z
    def suffix_potential(self,desired,weights=None):
        """Actual terminal class agreement under any starting
        automaton state for every trie suffix. One dynamic program;
        proposal only under repeated global transition edits (exact
        dirty trial later). Resource admission from actual table size.
        """
        D=dict(desired);G=None if weights is None else {c:F(v)for c,v in weights.items()};n=len(self.model.rows);N=len(self.states);L=self.L;W=self.W;A=Arena(L)
        if G is not None and any(v<0 for v in G.values()):raise ValueError('actual nonnegative source preference weights')
        if N*n>L.cells-L.live or N*n>W.cap-W.n:raise Refused('actual suffix proposal table capacity')
        A.add(N*n);T=[None]*N
        try:
            for i in range(N-1,-1,-1):
                C=defaultdict(F);R=[]
                for c in self.terminal[i]:C[D.get(c,0)]+=(F(1)if G is None else G.get(c,F(0)))
                for q,c in enumerate(self.model.labels):
                    W.charge(1+len(self.children[i]),kind='actual source classifier suffix potential')
                    z=C[c]
                    for b,j in self.children[i].items():z+=T[j][self.model.step(q,b)]
                    R.append(z)
                T[i]=tuple(R)
            # All actual use loci of each physical transition. If one
            # source use lies below another, this is only prioritization;
            # no false derivative or exact edit claim.
            out={}
            for key,I in self.uses.items():
                W.charge(n*len(I),kind='actual tied transition source priorities')
                out[key]=tuple(sum(T[i][q]for i in I)for q in range(n))
            return out
        finally:A.close()
    def transition_offers(self,desired,weights=None):
        """Joint learned byte operations from actual suffix contrast.
        If global potential preparation refuses, exact smaller terminal
        proposal route remains. Actual all-use trial, not potential,
        scores arbitrary simultaneous tied edits.
        """
        A=self.model;seen=set()
        try:P=self.suffix_potential(desired,weights)
        except (Refused,WorkRefused):return
        D=defaultdict(list)
        for (q,b),C in P.items():
            old=A.step(q,b);v=max(range(len(C)),key=lambda j:(C[j],-j))
            if C[v]<=C[old]:continue
            x=A.changed((((q,b),v),));D[q,v].append(((q,b),v))
            if x not in seen:seen.add(x);yield x
        for E in D.values():
            if len(E)>1:
                x=A.changed(E)
                if x not in seen:seen.add(x);yield x

    def operation_births(self,desired,weights=None):
        """Endogenous learned state behavior, not only final class:
        clone actual state, redirect source-born tied incoming cohort,
        then reuse the outgoing row whose actual suffix potential
        favors the observed latent contrast. A new output class may
        combine with an older transition program. This potential is
        priority only; repeated global use scored by exact dirty trie.
        """
        A=self.model;D=dict(desired);seen=set();H=defaultdict(Counter)
        try:P=self.suffix_potential(D,weights)
        except (Refused,WorkRefused):return
        for i,C in enumerate(self.terminal):
            if i:
                e=self.states[self.parent[i]],self.byte[i]
                for c in C:H[e][D.get(c,0)]+=1
        K=defaultdict(list)
        for e,V in P.items():
            q=A.step(*e);r=max(range(len(V)),key=lambda j:(V[j],-j))
            if r==q:continue
            C=H.get(e,{});c=max(C,key=lambda v:(C[v],-v))if C else A.labels[q]
            K[q,r,c].append(e)
            x=A.clone(q,(e,),label=c,copy_row=r)
            if x not in seen:seen.add(x);yield x
        for (q,r,c),E in K.items():
            if len(E)>1:
                x=A.clone(q,tuple(E),label=c,copy_row=r)
                if x not in seen:seen.add(x);yield x


def candidate(chart,key_state,new,*,compact=True):
    """Exact linked all-use classifier edit feeding existing latent
    key source score; full actual operation price and independent
    decoded joint acceptance still caller authority.
    """
    T=chart.trial(new);J=key_state.trial(T.edits);o=new.operation(chart.L,chart.W,compact=compact)
    return T,J,o

