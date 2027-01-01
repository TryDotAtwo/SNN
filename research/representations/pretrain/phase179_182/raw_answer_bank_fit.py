"""Full physical shared readout-bank tuning on fixed actual RTA term groups.

No independent per-use edits, no fixed empirical-count rate family. Pool
actual source sufficient statistics of any candidate shared row cluster.
Exact positive ticket-width row solver gives independent priced optima.
For a fixed distinct-row partition with all global bank IDs in one ULEB
byte, actual readout table lengths are invariant under numeric row-label
permutation. Thus optimize each pooled row separately per physical layout,
then price actual full CP/default and independently decode/replay.
All partitions if actual resource permits; otherwise actual merge/split/
reassignment proposals, honest unresolved upper. No raw/run.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import combinations
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from weak_answer_witness import Replay,checked_interval,DiagramLimit
from raw_typed_answer import AnswerRow,AnswerStats,Model,Bare,sig_wire,compact_sig,compact_table_wire
from typed_confidence_bank import table_wire
from raw_typed_grammar import VALUE,OP,REL
from causal_native_package import u,blob
from rta_price_bound import PriceLower
from rta_all_use import Edit,Trial
from answer_cardinality_bound import categorical,full_mle
from raw_answer_row_fit import row_frontier,row_lengths


def sum_pair(A):
    a=b=0
    for x,y in A:a+=x;b+=y
    return a,b

def canonical(P):return tuple(sorted((tuple(sorted(A))for A in P if A),key=lambda x:x[0]))

def partitions_bound(n,cap):
    """Exact Bell count until exceeding actual admissible work cap.
    No arbitrary group-count cutoff. A lower forecast, NOT wall proof."""
    A=[1]
    for j in range(1,n+1):
        B=[0]*(j+1)
        for k in range(1,j+1):B[k]=(A[k-1]if k-1<len(A)else 0)+(k*A[k]if k<len(A)else 0)
        z=sum(B)
        if z>cap:return None
        A=B
    return sum(A)

@dataclass(frozen=True)
class Witness:
    cp:bytes
    raw:tuple
    paid:tuple
    rows:tuple
    partition:tuple
    verified:bool

@dataclass(frozen=True)
class Result:
    winner:object
    best_provisional:object
    upper:int
    all_rate_complete:bool
    improving_complete:bool
    stats:dict

class SharedFrontiers:
    """Actual same complete histogram/answer dictionary arithmetic frontier.
    Old source NLL is a constant and intentionally not part of the key.
    Incomplete results are proposals only and not reused as exact fits.
    Optional bounded logical cache; no source data changes or probability
    assumptions. Full code still repriced for every actual structure."""
    def __init__(self,records):self.cap=records;self.records=0;self.D={}
    def get(self,k):return self.D.get(k)
    def put(self,k,v,cost):
        if not v.complete or k in self.D or self.records+cost>self.cap:return
        self.D[k]=v;self.records+=cost

class BankFit:
    def __init__(self,E,old_bytes,required_paid,source_token,old_token,verify,records,product_bits,*,physical=None,seed=None,accept=None,exact_rows=True,shared_frontiers=None,active_only=False):
        self.E=E;self.W=E.W;self.old_bytes=old_bytes;self.required=required_paid;self.source_token=source_token;self.old_token=old_token;self.verify=verify;self.cap=records;self.product_bits=product_bits;self.accept=accept;self.exact_rows=exact_rows;self.active_only=bool(active_only)
        self.keys=tuple(sorted(E.hist,key=lambda q:(sig_wire(q[0]),q[1])));self.groups=tuple(E.hist[k]for k in self.keys);self.N=len(self.groups);self.bits=E.bits;self.scale=1<<E.bits
        if not self.N:raise ValueError('actual nonempty fixed readout groups')
        self.old=E.total.old[1];self.raw_free=sum(g.upper(None,self.bits)for g in self.groups)
        # Every strictly improving CP obeys this mathematical physical cap
        # from observed-answer probability<=1 / actual free row ceiling.
        win_cap=old_bytes+(self.raw_free-required_paid-1)//(8*self.scale)
        self.physical=win_cap if physical is None else min(physical,win_cap)
        self.P=PriceLower(E.T,E.K,E.scheme,E.answers,self.W,E.bits,old_bytes,self.physical)
        M={('public',i):v for i,v in E.public.items()};M.update({('effect',k):v for k,v in E.cells.items()});self.fields=self.P.fields(M)
        self.max_m=min(self.N,self.P.max_bank(self.fields,self.N))
        self.invariant=self.max_m<=128 # complete potentially winning active bank width
        self.stats=Counter();self.pool_cache={};self.shared_frontiers=shared_frontiers;self.cache_records=0;self.offers=set();self.priced=set();self.price_cache={};self.best=required_paid;self.winner=None;self.provisional=None;self.closed=None;self.partition_done=True;self.rows_done=True;self.unresolved=False
        self.initial=self.seed_rows(seed)
        self.initial_bank=tuple(sorted(set(self.initial),key=AnswerRow.wire));self.base=E.base+sum(g.records for g in self.groups)+len(self.keys)+(0 if shared_frontiers is None else shared_frontiers.records)
        self.check(0,1,'actual fixed readout group preparation')
    def check(self,n=0,w=1,k='shared answer bank'):
        if self.base+self.cache_records+n>self.cap:raise Refused('actual bank logical records')
        self.W.charge(w,self.base+self.cache_records+n,k)
    def seed_rows(self,seed):
        if seed is None:return tuple(self.E.row[k]for k in self.keys)
        M=Model.read(seed if type(seed)is bytes else seed.wire())
        if M.answers!=self.E.answers:raise ValueError('same actual answer literal dictionary')
        if isinstance(M,Bare):return tuple(M.default for k in self.keys)
        if M.scheme.wire()!=self.E.scheme.wire()or M.effects.K!=self.E.K:raise ValueError('same actual fixed typed graph')
        for i,v in self.E.public.items():
            a=self.E.T.atoms[i]
            q=(M.value_types if a.sort==VALUE else M.op_types).type(a.observable)
            if q!=v:raise ValueError('different actual public type map')
        R={(s,a):z[0]for s,A in zip(M.esigs,M.effects.rows)for a,z in A if z[0]}
        if R!={k:v for k,v in self.E.cells.items()if v}:raise ValueError('different actual fixed effect bank')
        return tuple(M.readout(s,a)for s,a in self.keys)
    def partition(self,rows):
        D=defaultdict(list)
        for i,r in enumerate(rows):D[r].append(i)
        return canonical(D.values())
    def pool(self,A):
        D=Counter();a=b=0
        for i in A:
            g=self.groups[i];D.update(dict(g.counts));a+=g.old[0];b+=g.old[1]
        return AnswerStats(tuple(sorted(D.items())),self.bits,(a,b))
    def frontier(self,A):
        g=self.pool(A);# old inverse is constant for candidate row order
        key=g.counts
        r=self.pool_cache.get(key)
        shared_key=(self.E.answers,self.bits,self.product_bits,self.exact_rows,key)
        if r is None and self.shared_frontiers is not None:r=self.shared_frontiers.get(shared_key)
        if r is None:
            # Fit with zero old ledger; reuse same actual histogram across
            # all source groups regardless old model probabilities.
            q=AnswerStats(g.counts,self.bits)
            r=row_frontier(q,self.E.answers,self.W,product_bits=self.product_bits,records=max(0,self.cap-self.base-self.cache_records),exact=self.exact_rows,extra_rows=(),retain_aliases=True)
            self.stats['row_frontiers']+=1;self.stats['integer_boxes']+=r.boxes
            cost=len(key)+1+sum(3+len(x.row.extra)for x in r.offers)
            if self.base+self.cache_records+cost<=self.cap:
                self.pool_cache[key]=r;self.cache_records+=cost
                if self.shared_frontiers is not None:self.shared_frontiers.put(shared_key,r,cost)
        if not r.complete:self.rows_done=False
        return g,r
    def prefix_fields(self):return self.fields
    def overhead(self,P,mode):
        """Exact fixed structure + mapping fields EXCLUDING row payloads,
        under one-byte distinct bank IDs. Choose min actual default cluster
        via same codec lengths; no arbitrary numeric label choice.
        Bare collapses every structure field and has one row payload.
        """
        P=canonical(P);m=len(P)
        if m==1:return 4+self.P.ansbytes
        if m>128:raise ValueError('actual distinct bank ID width not invariant')
        G={}
        for j,A in enumerate(P):
            for i in A:G[i]=j
        h=self.fields[mode]+self.P.ansbytes+len(u(m))+1 # default ID width1
        best=None
        for d in range(m):
            D=defaultdict(list)
            for i,(s,a)in enumerate(self.keys):
                if G[i]!=d:D[s].append((a,(G[i],)))
            z=h+len(u(len(D)))
            for s,A in D.items():
                A=tuple(sorted(A));K=tuple(self.E.K[t]for t in(OP,*s[1]))
                if mode==0:z+=len(sig_wire(s))+len(blob(table_wire(A,K)))
                else:z+=len(compact_sig(s))+len(compact_table_wire(A,K,m,d))
            self.check(0,len(self.keys)+len(D),'actual distinct partition table tariff')
            best=z if best is None else min(best,z)
        return best
    def wire(self,rows,raw,require_complete=False):
        E=self.E;R=dict(zip(self.keys,rows));J=Trial(Edit(),{}, {},{},dict(E.hist),R,raw,0,0)
        return E.wire(J,require_price_complete=require_complete)
    def score(self,rows):return sum_pair(g.score(r,self.E.answers)for g,r in zip(self.groups,rows))
    def record(self,u):self.closed=u if self.closed is None else max(self.closed,u)
    def price(self,rows,require_complete=False,verify_winner=True):
        rows=tuple(rows)
        if len(rows)!=self.N:raise ValueError('one actual answer row per source identity')
        key=(rows,require_complete)
        if key in self.price_cache:return self.price_cache[key]
        raw=self.score(rows);P=self.partition(rows);self.check(len(rows),len(rows),'actual shared-bank aggregate score')
        # Entire model lower, not standalone row fee. If candidate cannot
        # win but needed as provisional structural step, caller still can
        # price it; here all finite shared row offers actual wire.
        cp=self.wire(rows,raw,require_complete);fee=self.P.ticks(len(cp));paid=raw[0]-fee,raw[1]-fee;self.stats['physical_offers']+=1
        Z=Witness(cp,raw,paid,rows,P,False)
        if self.active_only and cp[:4] in(b'RAB1',b'RAB2'):return Z
        if self.base+self.cache_records+len(rows)+1<=self.cap:self.price_cache[key]=Z;self.cache_records+=len(rows)+1
        if self.provisional is None or paid[0]>self.provisional.paid[0]:self.provisional=Z
        self.record(paid[1])
        if not verify_winner or paid[0]<=self.best or len(cp)>self.physical:return Z
        R=self.verify(cp);self.stats['independent_replays']+=1
        if not isinstance(R,Replay)or not R.complete or R.cp!=cp or R.source_token!=self.source_token or R.old_token!=self.old_token or R.bits!=self.bits or R.frames!=self.E.total.N:raise Refused('actual independent full-answer replay')
        a,b=checked_interval(R.raw)
        if a>raw[1]or b<raw[0]:raise ValueError('actual shared row aggregate/replay disagreement')
        if a-fee<=self.required:return Z
        raw=(max(a,raw[0]),min(b,raw[1]));paid=raw[0]-fee,raw[1]-fee;Z=Witness(cp,raw,paid,rows,P,True)
        if paid[0]>self.best:
            self.best=paid[0];self.winner=Z;self.stats['verified_lower_improvements']+=1
            if self.accept is not None:self.accept(Z,R,self.required)
        return Z
    def evaluate_partition(self,P,strict_price=False):
        """Per-layout independent row optimization exact upper for any
        distinct-row law on this partition when IDs one byte. Numeric
        optimizers may collide; actual compressed code then no larger.
        Such coalescence belongs another partition in complete search.
        """
        P=canonical(P);m=len(P);self.stats['partitions']+=1
        if tuple(sorted(i for A in P for i in A))!=tuple(range(self.N)):raise ValueError('actual complete group partition')
        if m>self.max_m and m>1 or self.active_only and m==1:return None
        Q=[self.frontier(A)for A in P];bounds=[];best=None
        for mode in(0,1):
            rows=[None]*self.N
            for A,(g,r)in zip(P,Q):
                z=r.best_legacy.row if mode==0 else r.best_compact.row
                for i in A:rows[i]=z
            Z=self.price(rows,require_complete=strict_price)
            if best is None or Z.paid[0]>best.paid[0]:best=Z
            if m<=128:
                # upper from actual per-row paid objective; pooled old
                # inverse ticks added exactly once per cluster.
                U=sum(r.paid_upper[mode]+g.old[1]for g,r in Q)-self.P.ticks(self.overhead(P,mode))
                bounds.append(U)
        if bounds:
            U=max(bounds);self.record(U)
            # If per-row unresolved but partition cannot beat strongest
            # witnessed lower, strict decision remains resolved.
            if U>self.best and any(not r.complete for _,r in Q):self.unresolved=True
            return U
        self.unresolved=True;return None
    def global_upper(self):
        """All-rate fixed graph source ceiling, not finite offered rows.
        Charge actual fixed structural fields, physical row cardinality;
        bare constant separately. Safe fallback independent MLE."""
        E=self.E;m=max(1,self.max_m);A=[dict(g.counts)for g in self.groups];C=Counter()
        for x in A:C.update(x)
        b=self.old+full_mle((C,),self.bits)[1]-self.P.ticks(self.P.bare)
        if m<2:return self.required if self.active_only else b
        try:
            Q=categorical(A,m,self.bits,self.W,max(0,self.cap-self.base-self.cache_records),self.product_bits)
            u=max(self.old+Q.at(j)-self.P.ticks(self.P.active_fields(self.fields,j))for j in range(2,m+1))
        except (Refused,MemoryError,RecursionError):u=self.raw_free-self.P.ticks(self.P.active_fields(self.fields,2))
        return u if self.active_only else max(b,u)
    def partial_upper(self,P,j):
        # Current distinct cluster constraints; every future group may
        # independently fit arbitrary new row. Future merging cannot
        # improve beyond this free ceiling; code floor for current m.
        raw=sum(self.pool(A).upper(None,self.bits)for A in P)+sum(g.upper(None,self.bits)for g in self.groups[j:]);m=len(P)
        floor=self.P.bare if m<=1 and not self.active_only else self.P.active_fields(self.fields,max(2,m))
        return raw-self.P.ticks(floor)
    def offered_partitions(self):
        """Data-born shared bank: actual current partition, all pair
        cluster merges, splits by actual group membership and observed
        empirical category order. No fixed user family or claim global.
        """
        P=self.partition(self.initial);yield P;yield (tuple(range(self.N)),)
        for a,b in combinations(range(len(P)),2):yield canonical(tuple(A for j,A in enumerate(P)if j not in(a,b))+(P[a]+P[b],))
        labels=tuple(self.E.answers)
        for j,A in enumerate(P):
            if len(A)<2:continue
            rest=tuple(B for k,B in enumerate(P)if j!=k)
            for i in A:yield canonical(rest+((i,),tuple(x for x in A if x!=i)))
            for y in labels:
                Q=tuple(sorted(A,key=lambda i:F(dict(self.groups[i].counts).get(y,0),self.groups[i].N)))
                for k in range(1,len(Q)):
                    if F(dict(self.groups[Q[k-1]].counts).get(y,0),self.groups[Q[k-1]].N)==F(dict(self.groups[Q[k]].counts).get(y,0),self.groups[Q[k]].N):continue
                    yield canonical(rest+(Q[:k],Q[k:]))
    def alias_offers(self,P):
        """Existing/genuine pooled row codebooks: linked all-use cluster
        replacements and reassignments may reduce actual table bytes.
        Numeric rows dominated standalone can still be reused aliases.
        """
        R=list(self.initial);A=[]
        for B in P:
            _,Q=self.frontier(B);A.extend(q.row for q in Q.offers)
            for q in Q.offers:
                D=list(R)
                for i in B:D[i]=q.row
                yield tuple(D)
        bank=tuple(sorted(set(A)|set(R),key=AnswerRow.wire))
        for i in range(self.N):
            for r in bank:
                if r==R[i]:continue
                D=list(R);D[i]=r;yield tuple(D)
        # Simultaneous nearest-source-score bank reassignment; actual CP
        # paid repricing authority, not independent code assumption.
        yield tuple(max(bank,key=lambda r:g.score(r,self.E.answers)[0])for g in self.groups)
    def solve(self,exact_partition=None,alias_menu=True):
        """All possible finite row-law partitions when actual Bell forecast
        admits and all one-byte bank IDs guaranteed among potential winners.
        Otherwise data-derived partition/alias proposals. No false family
        completeness on resource refusal or wider bank IDs.
        """
        U=self.global_upper();root=U
        if U<=self.best:return Result(None,None,U,False,True,dict(self.stats))
        left=max(0,self.W.cap-self.W.n)
        count=partitions_bound(self.N,left//max(1,self.N))
        run_exact=self.invariant and (count is not None if exact_partition is None else bool(exact_partition))
        visited=set();done=True
        try:
            self.price(self.initial)
            if run_exact:
                P=[[0]]
                def go(j):
                    self.check(self.N+sum(map(len,P)),1,'actual row partition branch');m=len(P)
                    if m>self.max_m and m>1:return
                    z=self.partial_upper(P,j)
                    if z<=self.best:self.record(z);self.stats['partition_boxes_excluded']+=1;return
                    if j==self.N:self.evaluate_partition(P,strict_price=True);return
                    for A in P:
                        A.append(j);go(j+1);A.pop()
                    if m<self.max_m or m==0:P.append([j]);go(j+1);P.pop()
                go(1)
            else:
                done=False
                for P in self.offered_partitions():
                    if P in visited:continue
                    self.check(len(visited)*self.N,1,'actual partition proposal cache');visited.add(P)
                    self.evaluate_partition(P)
                if alias_menu:
                    for rows in self.alias_offers(self.partition(self.initial)):self.price(rows)
        except (Refused,MemoryError,RecursionError,Unresolved,DiagramLimit):done=False
        H=min(root,self.closed)if done and self.closed is not None else root
        if self.winner is not None:H=max(H,self.winner.paid[1])
        # Complete finite all-rate enclosure (not exact rank if overlapping).
        # The physical cap derived from strict threshold may omit worse
        # models: H valid for all POTENTIALLY improving candidates; if no
        # improvement, no claim of unconstrained numerical global optimum.
        improved=done and H<=self.best
        return Result(self.winner,self.provisional,H,bool(done and self.rows_done and self.invariant),improved,dict(self.stats,exact_partition=run_exact,bank_ID_width_invariant=self.invariant,offered_partition_forecast=count,winning_cp_cap=self.physical,max_bank=self.max_m))

