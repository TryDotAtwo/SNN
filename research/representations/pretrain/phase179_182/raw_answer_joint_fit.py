"""Joint tied operation + full physical row-bank training, source-only.

Structural candidate evaluation uses existing actual dirty typed term delta,
then optimizes ALL touched/untouched readout groups jointly via learned
shared row bank on the edited fixed graph. No new parser or runtime. Do not
reject structural edits just because the independent empirical-count row
fitter paid score is low. Actual safe row-law entropy + fixed structure
minimum fee screens before numeric row fitting. Reuse complete row
frontiers keyed by actual histogram across all shared structural edits.
Independent decoded full source only strict promising candidates.
"""
from dataclasses import dataclass
from collections import Counter
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from weak_answer_witness import DiagramLimit
from raw_typed_answer import AnswerStats,AnswerRow,Model,Bare
from rta_all_use import Trial,Edit,ContrastProposals
from rta_price_bound import PriceLower
from raw_answer_bank_fit import BankFit,SharedFrontiers
from answer_cardinality_bound import full_mle,categorical

class EditedView:
    """Actual source-fixed readout groups after one complete tied structural
    trial. Only the row-fit interface of Epoch, not a fake new source graph.
    Full CP materializer delegates to SAME original Epoch and J.edit.
    """
    def __init__(self,E,J,warm=None):
        self.parent=E;self.edit=J.edit;self.T=E.T;self.K=E.K;self.scheme=E.scheme;self.answers=E.answers;self.W=E.W;self.bits=E.bits;self.total=E.total
        self.public=dict(E.public);self.public.update(dict(J.edit.public));self.cells=dict(E.cells);self.cells.update(dict(J.edit.effects));self.hist=dict(E.hist);R=dict(E.row)
        for k,g in J.hist.items():
            if g.N:self.hist[k]=g;R[k]=J.rows[k]
            else:self.hist.pop(k,None);R.pop(k,None)
        # Warm actual prior readout law indexed by SAME typed key. A new
        # route can reuse old physical fallback; count row is another offer.
        if warm is not None:
            if warm.answers!=E.answers:raise ValueError('actual same warm answer dictionary')
            if isinstance(warm,Bare):R={k:warm.default for k in self.hist}
            else:R={k:warm.readout(*k)for k in self.hist}
        self.row=R;self.base=E.base+len(self.public)+len(self.cells)+len(self.row)+sum(g.records for g in self.hist.values())
        if self.base>E.cap:raise Refused('edited fixed graph row groups logical records')
        E.W.charge(len(self.public)+len(self.hist),self.base,'actual edited row-view preparation')
    def wire(self,J=None,require_price_complete=False):
        rows=self.row if J is None else J.rows;raw=None if J is None else J.raw
        if set(rows)!=set(self.hist):raise ValueError('actual complete edited readout group rows')
        # Original Epoch removes old groups absent from edited graph.
        H={k:self.hist.get(k,AnswerStats((),self.bits))for k in set(self.parent.hist)|set(self.hist)}
        Q=Trial(self.edit,{}, {},{},H,rows,raw,0,0)
        return self.parent.wire(Q,require_price_complete=require_price_complete)

@dataclass(frozen=True)
class JointResult:
    winner:object
    edit:object
    best_provisional:object
    upper:object
    complete_offered:bool
    stats:dict


def fixed_upper(V,old_bytes,required,physical,records,product_bits,cardinality=True):
    """All actual proper row laws on edited fixed graph; structural field
    floor from all actual edited public/cell values. No empirical count-row
    score used for exclusion. Bound includes constant Bare collapse.
    """
    P=PriceLower(V.T,V.K,V.scheme,V.answers,V.W,V.bits,old_bytes,physical);M={('public',i):v for i,v in V.public.items()};M.update({('effect',k):v for k,v in V.cells.items()});F0=P.fields(M)
    raw=sum(g.upper(None,V.bits)for g in V.hist.values());C=dict(V.total.counts);bare=V.total.upper(None,V.bits)-P.ticks(P.bare)
    n=P.max_bank(F0,len(V.hist));n=min(len(V.hist),n)
    if n<2:return bare,None
    z=raw-P.ticks(P.active_fields(F0,2))
    if not cardinality or max(z,bare)<=required:return max(z,bare),z
    try:
        A=[dict(g.counts)for g in V.hist.values()];Q=categorical(A,n,V.bits,V.W,max(0,records-V.base),product_bits)
        z=min(z,max(V.total.old[1]+Q.at(m)-P.ticks(P.active_fields(F0,m))for m in range(2,n+1)))
    except (Refused,MemoryError,RecursionError):pass
    return max(z,bare),z


def joint_fit_epoch(E,offers,old_bytes,required_paid,source_token,old_token,verify,records,product_bits,*,physical=None,seed=None,accept=None,exact_partition=None,exact_rows=True,shared=None,active_only=False):
    """Finite actual offered structural edits + all-rate fixed-graph row
    optimization when admitted, otherwise source-derived row proposals.
    Do not confuse exact finite structural OFFER completion with arbitrary
    architecture search. Full paid strict lower vs fixed incumbent upper.
    `active_only` rejects bare candidates at acceptance; safe upper ignores
    bare only after explicit separate actual control. All costs charged.
    """
    W=E.W;S=1<<E.bits;root=E.total.old[1]-8*(E.mandatory_bytes()-old_bytes)*S;best=required_paid;winner=win_edit=provisional=None;H=None;stats=Counter();complete=True;remaining=False
    warm=None if seed is None else Model.read(seed if type(seed)is bytes else seed.wire())
    cache=SharedFrontiers(max(0,records-E.base))if shared is None else shared
    P0=PriceLower(E.T,E.K,E.scheme,E.answers,W,E.bits,old_bytes,physical);bare=E.total.upper(None,E.bits)-P0.ticks(P0.bare)
    root=max(root,bare)
    def bound(w):
        nonlocal H
        H=w if H is None else max(H,w)
    try:
        try:E.compile_support()
        except (Refused,MemoryError):pass
        for J in offers:
            stats['structural_offers']+=1
            # Same actual support cone: unaffected call identities fixed,
            # but allow arbitrary proper shared row refit for all of them.
            U=E.support_upper(E.support(J))-P0.ticks(P0.bare)
            if U<=best:stats['support_exclusions']+=1;bound(U);continue
            T=E.trial(J);stats['dirty_effects']+=T.dirty_effects;stats['changed_calls']+=T.changed_calls
            V=EditedView(E,T,warm)
            U,A=fixed_upper(V,old_bytes,best,physical,records,product_bits)
            if active_only:U=A if A is not None else best
            if U<=best:stats['fixed_graph_exclusions']+=1;bound(U);continue
            # This is full row-bank tuning under exact edited structure,
            # not per-call local row score. Bound remains safe if partial.
            def accepted(Z,R,threshold):
                if active_only and Z.cp[:4] in(b'RAB1',b'RAB2'):return
                if accept is not None:accept(Z,R,threshold,J)
            def checked(cp):
                # Separate actual bare control: do not accidentally verify
                # it as a learned structural winner. Basis still valid.
                return verify(cp)
            F=BankFit(V,old_bytes,required_paid,source_token,old_token,checked,records,product_bits,physical=physical,accept=accepted,exact_rows=exact_rows,shared_frontiers=cache,active_only=active_only)
            F.best=max(F.best,best) # robust-lower ranking only, fixed strict acceptance
            R=F.solve(exact_partition=exact_partition)
            stats['bank_fits']+=1;stats.update({k:v for k,v in R.stats.items()if type(v)is int and k in ('row_frontiers','integer_boxes','physical_offers','independent_replays','partitions')})
            bound(min(U,R.upper));complete&=(R.all_rate_complete or R.improving_complete or min(U,R.upper)<=best)
            Z=R.best_provisional
            if Z is not None and (provisional is None or Z.paid[0]>provisional.paid[0]):provisional=Z
            Z=R.winner
            if Z is not None and Z.paid[0]>best and (not active_only or Z.cp[:4] not in(b'RAB1',b'RAB2')):best=Z.paid[0];winner=Z;win_edit=J
    except (Refused,DiagramLimit,MemoryError,RecursionError,Unresolved):complete=False;remaining=True
    if remaining:H=root if H is None else max(H,root)
    if winner is not None:H=max(winner.paid[1],H if H is not None else winner.paid[1])
    return JointResult(winner,win_edit,provisional,H,complete,dict(stats,shared_frontier_records=cache.records))

