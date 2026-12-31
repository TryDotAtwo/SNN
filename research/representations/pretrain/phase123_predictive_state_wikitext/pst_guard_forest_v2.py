"""Exact source guard quotient and paid frontier for actual PST1 maps.

No new model/fitter. Current PST public longest-prefix key dispatch.
Existing guard boundaries cut prefix trie into support components.
Within each, candidate affected-key set = own actual terminal plus
unblocked child supports. Nonempty equal supports collapse unary
chains; source representative chosen by actual physical guard tariff.
Same-map multi-guard offers reduce to antichains; per-document first
post-action deviation suffix ceilings admit whole subtrees/sets.
Independent earlier owner-specific components remain separate.
"""
from dataclasses import dataclass
from collections import defaultdict
from heapq import heappush,heappop
from reward_transducer_search import uv,blob
from predictive_state_operations import Model,Refused

def field_delta(M,g):
    """Reference-independent actual dispatch/default field delta when
    replacing/adding one guard, excluding new ref bytes and *shared*
    dispatch count header. Existing guard always no dearer than new
    equal-support representative."""
    if not g:return -len(uv(M.default)),0
    if g in M.dispatch:return -len(uv(M.dispatch[g])),0
    return len(blob(g)),1

def tail_bytes(M):
    return len(uv(M.default))+len(uv(len(M.dispatch)))+sum(len(blob(g))+len(uv(r))for g,r in M.dispatch.items())

def lift_prefix_floor(M,new_states,work=None):
    """Neutral extension retaining ALL old rows, old map ordering and
    old state subset invariant. Each retained lift map can restrict its
    encoding to old subset without larger old code: dense, identity
    exceptions, constant or earlier-map composition. Thus prefix
    nondecrease + actual K header + min two-byte positive new rows.
    Arbitrary old-row edits/deletions are NOT covered."""
    if type(new_states)is not int or new_states<0:raise ValueError('neutral lift count')
    return len(M.prefix(work))+len(uv(M.K+new_states))-len(uv(M.K))+2*new_states

def absolute_floor(M,K):
    """Any nonneutral actual PST1 model with same base, arbitrary rows/
    maps. At least one map record (map payload >=2 bytes+blob length),
    each positive row >=2 bytes, actual fixed wrapper/headers."""
    if type(K)is not int or K<1:raise ValueError('positive states')
    return 4+len(blob(M.base))+1+len(uv(K))+2*K+1+3+1+1

def width_cap(M,old_cp,bits,raw_upper,incumbent=0,cp_cap=None,work=None,neutral_lift=True):
    """Largest possibly payable state count under actual physical lower.
    Strict improvement of integer tick lower requires fee < raw_upper
    -incumbent. Absolute/retained-neutral-lift floors monotone in K.
    All widths beyond result certified excluded within declared scope.
    """
    scale=8*(1<<bits)
    cap=len(old_cp)+(raw_upper-incumbent-1)//scale
    if cp_cap is not None:cap=min(cap,cp_cap)
    if neutral_lift:
        prefix=len(M.prefix(work));tail=1+len(uv(len(M.dispatch)))+sum(len(blob(g))+1 for g in M.dispatch)
        def f(K):return prefix+len(uv(K))-len(uv(M.K))+2*(K-M.K)+tail
        lo=M.K+1;hi=M.K+max(0,(cap-prefix-tail)//2)+1
    else:
        f=lambda K:absolute_floor(M,K);lo=1;hi=max(1,cap//2+1)
    if f(lo)>cap:return lo-1
    a,b=lo,max(lo,hi)
    while a<b:
        if work is not None:work.charge(1,kind='pst_actual_width_floor')
        q=(a+b+1)//2
        if f(q)<=cap:a=q
        else:b=q-1
    return a

@dataclass
class Class:
    children:tuple
    terminal:bytes|None
    rep:bytes
    field:int
    new:int
    parent:int|None=None
    upper:int=0

class Forest:
    """Actual distinct key first occurrences and old directed suffix NLL
    upper arrays. If row/state birth is not neutral until selected
    triggers, these first-deviation uppers do NOT apply.
    """
    def __init__(self,M,first,ceiling,work,external_records=0):
        self.M=M;self.F=first;self.U=tuple(ceiling);self.W=work;self.ext=external_records # packed immutable suffix views
        self.scale=None;C=[{}];G=[b''];T=[None];start=work.n
        # Exact actual prefix trie, not materialized support lists.
        for k,J in first.items():
            if not isinstance(k,bytes)or not k:raise ValueError('actual nonempty PST event key')
            p=0
            for i,c in enumerate(k,1):
                work.charge(1,external_records+3*len(C),'pst_guard_trie')
                q=C[p].get(c)
                if q is None:
                    q=len(C);work.charge(0,external_records+3*(q+1),'pst_guard_trie_new')
                    C[p][c]=q;C.append({});G.append(k[:i]);T.append(None)
                p=q
            if T[p] is not None:raise ValueError('unique actual key')
            T[p]=k
            if not J or any(not 0<=d<len(self.U)or not 0<=i<len(self.U[d])-1 for d,i in J.items()):raise ValueError('actual first occurrence extent')
        A=[];I=[None]*len(C)
        # Child nodes allocated after parents; reverse insertion is
        # postorder. Guard boundaries are cut, no false support nesting.
        for p in range(len(C)-1,-1,-1):
            g=G[p];kids=tuple(I[q]for q in C[p].values()if G[q]not in M.dispatch and I[q] is not None)
            n=len(kids)+int(T[p]is not None);work.charge(1+len(C[p]),external_records+4*len(C)+len(A)*5,'pst_guard_support_quotient')
            if not n:continue
            f,new=field_delta(M,g)
            if n==1 and T[p]is None:
                j=kids[0];x=A[j]
                # Existing ref replacement always dominates equal
                # support insertion. Among new guards same count header.
                if (f,new,g)<(x.field,x.new,x.rep):
                    x.rep,x.field,x.new=g,f,new
            else:
                j=len(A);work.charge(0,external_records+4*len(C)+5*(j+1),'pst_guard_class')
                A.append(Class(kids,T[p],g,f,new))
                for h in kids:
                    if A[h].parent is not None:raise AssertionError('laminar actual support forest')
                    A[h].parent=j
            I[p]=j
        self.classes=tuple(A);self.roots=tuple(i for i,x in enumerate(A)if x.parent is None)
        self.nodes=len(C);self.key_count=len(first);self.records=5*len(A)+len(self.roots);self.trie_prep_work=work.n-start
        del C,G,T,I
        # Compute upper once by destructive small-to-large union of
        # child first maps. No retained doc map per ancestor.
        U=self.weights((0,)*len(self.U))
        for x,u in zip(self.classes,U):x.upper=u
        self.prep_work=work.n-start
    @classmethod
    def from_tape(cls,tape,M,ceiling,work,external_records=0):
        if tape.base!=M.base:raise ValueError('same public tape')
        F=defaultdict(dict);n=0
        for d,D in enumerate(tape.docs):
            for i,(l,c)in enumerate(D):
                work.charge(1,external_records+tape.N+len(tape.P)+len(F)+n,'pst_guard_first_only')
                k=M.key(l,c)
                if d not in F[k]:
                    n+=1;F[k][d]=i
        return cls(M,F,ceiling,work,external_records+tape.N+len(tape.P)+len(F)+n+sum(map(len,ceiling)))
    @classmethod
    def from_bank(cls,bank,ceiling,work):
        # Existing actual support bank remains owner of compile/replay.
        return cls(bank.skel,bank.first,ceiling,work,bank.resident()+sum(map(len,ceiling)))
    def keys(self,j):
        """Lazily materialize exact actual support only for chosen class."""
        S=[j]
        while S:
            i=S.pop();x=self.classes[i];self.W.charge(1,self.ext+self.records+len(S),'pst_guard_keys')
            if x.terminal is not None:yield x.terminal
            S.extend(x.children)
    def contribution(self,d,i,tau):return max(0,self.U[d][i+1]-tau[d])
    def weights(self,tau):
        """w_j=Σ_d (U_d[first_j+1]−tau_d)_+ exactly. Child first maps
        destructively consumed, each actual doc record moves only into
        no-smaller map (small-to-large); shared source first input
        remains immutable. Named scratch admitted, no RSS claim."""
        tau=tuple(tau)
        if len(tau)!=len(self.U)or any(type(x)is not int or x<0 for x in tau):raise ValueError('nonnegative actual tick offsets')
        V=[0]*len(self.classes);live=0
        def walk(j):
            nonlocal live
            x=self.classes[j];A={};s=0
            for h in x.children:
                B,t=walk(h)
                # Child consumed immediately; no simultaneous retained
                # doc-first maps for all trie leaves. Swap largest map.
                if len(B)>len(A):A,B=B,A;s,t=t,s
                self.W.charge(len(B),self.ext+self.records+live+len(V),'pst_dfs_small_large_doc_union')
                live-=len(B)
                for d,i in B.items():
                    q=A.get(d)
                    if q is None:
                        self.W.charge(0,self.ext+self.records+live+len(V)+1,'pst_dfs_doc_first_admission');A[d]=i;s+=self.contribution(d,i,tau);live+=1
                    elif i<q:A[d]=i;s+=self.contribution(d,i,tau)-self.contribution(d,q,tau)
            if x.terminal is not None:
                B=self.F[x.terminal];self.W.charge(len(B),self.ext+self.records+live+len(V),'pst_support_terminal_first')
                for d,i in B.items():
                    q=A.get(d)
                    if q is None:
                        self.W.charge(0,self.ext+self.records+live+len(V)+1,'pst_dfs_doc_first_admission');A[d]=i;s+=self.contribution(d,i,tau);live+=1
                    elif i<q:A[d]=i;s+=self.contribution(d,i,tau)-self.contribution(d,q,tau)
            V[j]=s
            return A,s
        for j in self.roots:
            A,s=walk(j);live-=len(A);del A
        if live:raise AssertionError('actual support forest DFS')
        return tuple(V)
    def firsts(self,ids):
        """Union first trigger for selected guard set. Lazily enumerate
        actually selected disjoint supports; safe even redundant sets."""
        A={}
        for j in ids:
            for k in self.keys(j):
                B=self.F[k];self.W.charge(len(B),self.ext+self.records+len(A),'pst_joint_actual_first')
                for d,i in B.items():A[d]=min(A.get(d,i),i)
        return A
    def single_offers(self,old_cp,bits,incumbent=0,new_states=0,prefix_floor=None,cp_cap=None):
        """Yield representative (raw upper,guard,class ID,min CP bytes)
        in safe best-first frontier. Exact finite SINGLE guard quotient
        for same offered map/row family; descendants below paid upper
        safely excluded. No future-behavior equivalence asserted."""
        scale=8*(1<<bits);M=self.M;oldn=len(old_cp)
        if prefix_floor is None:prefix_floor=lift_prefix_floor(M,new_states,self.W)
        fixed=prefix_floor+tail_bytes(M);n=len(M.dispatch)
        fee=[]
        for x in self.classes:
            z=fixed+x.field+1+len(uv(n+x.new))-len(uv(n))
            if M.neutral()and new_states==0 and not x.rep:z=min(z,len(M.base))
            fee.append(z)
        lower=[]
        for j,x in enumerate(self.classes):lower.append(min((fee[j],)+tuple(lower[h]for h in x.children)))
        Q=[];stats=defaultdict(int);self.single_stats=stats
        def push(j):
            x=self.classes[j];u=x.upper-scale*(lower[j]-oldn)
            self.W.charge(1,self.ext+self.records+len(Q)+len(fee)+len(lower),'pst_guard_subtree_bound')
            if u<=incumbent or cp_cap is not None and lower[j]>cp_cap:stats['subtree_pruned']+=1;return
            heappush(Q,(-u,j))
        for j in self.roots:push(j)
        while Q:
            _,j=heappop(Q);x=self.classes[j]
            stats['popped']+=1
            if x.upper-scale*(fee[j]-oldn)>incumbent and (cp_cap is None or fee[j]<=cp_cap):
                stats['offers']+=1;yield x.upper,x.rep,j,fee[j]
            for h in x.children:push(h)
    def joint_upper(self,old_cp,bits,tau=None,new_states=0,prefix_floor=None,ref_bytes=1,cp_cap=None):
        """Same-map arbitrary nonempty guard antichain safe PAID upper:
        U(A)=Σ_d max_{g∈A}u_gd ≤Σ tau_d+Σ_{g∈A}w_g(tau).
        Exact linear antichain DP, actual field fee once/guard plus
        shared fixed prefix/tail floor; count-header lower relaxed in
        resource-light route. Witness is PROPOSAL only; no raw score.
        """
        if type(ref_bytes)is not int or ref_bytes<1:raise ValueError('actual map-ref byte lower')
        M=self.M;scale=8*(1<<bits);oldn=len(old_cp);tau=(0,)*len(self.U)if tau is None else tuple(tau)
        W=self.weights(tau);fixed=(lift_prefix_floor(M,new_states,self.W)if prefix_floor is None else prefix_floor)+tail_bytes(M)
        # Neutral bare CP is exceptional only r=0/K1, where no state
        # map can change old raw law. This bound still includes OFF.
        if M.neutral()and new_states==0:return {'upper':0,'witness':(),'raw_witness_upper':0,'scope':'neutral singleton no structural improvement'}
        V=[];take=[]
        for j,x in enumerate(self.classes):
            own=W[j]-scale*(x.field+ref_bytes)
            child=sum(V[h]for h in x.children)
            # Empty choice allowed for independent subtrees; exact
            # relaxation may pick empty globally, harmless upper of
            # all nonempty sets even when constant fixed negative.
            if own>max(0,child):V.append(own);take.append(True)
            else:V.append(max(0,child));take.append(False)
            self.W.charge(1+len(x.children),self.ext+self.records+len(V)+len(take),'pst_joint_antichain_dp')
        S=list(self.roots);A=[]
        while S:
            j=S.pop()
            if take[j]:A.append(j)
            elif V[j]>0:S.extend(self.classes[j].children)
        const=sum(tau)-scale*(fixed-oldn);u=max(0,const+sum(V[j]for j in self.roots))
        F=self.firsts(A);raw=sum(self.U[d][i+1]for d,i in F.items())
        # Actual additive field count and shared ULEB header for the
        # witness. Not claim cheapest actual appended map/library.
        new=sum(self.classes[j].new for j in A);size=fixed+sum(self.classes[j].field+ref_bytes for j in A)+len(uv(len(M.dispatch)+new))-len(uv(len(M.dispatch)))
        return dict(upper=u,witness=tuple(self.classes[j].rep for j in A),ids=tuple(A),raw_witness_upper=raw,witness_floor=size,
                    witness_paid_proxy=raw-scale*(size-oldn),next_tau=tuple(self.U[d][F[d]+1]if d in F else 0 for d in range(len(self.U))),
                    scope='all offered same-map support antichains, relaxed shared count fee',witness_cap_possible=cp_cap is None or size<=cp_cap)
    def stats(self):
        return dict(trie_nodes=self.nodes,keys=self.key_count,classes=len(self.classes),components=len(self.roots),retained_named=self.records,trie_prep_work=self.trie_prep_work,all_prep_work=self.prep_work)
