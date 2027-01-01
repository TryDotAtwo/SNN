"""Actual source acquisition for RBP1. No corpus/labels in this file.

One fixed causal route and actual typed operand/operation offers.
Same old target ledger for every structure, share typed operand,
call and emitted-word response per boundary within admitted batch.
No fixed-trajectory shortcut for counterfactual cursor/effect reads;
complete candidate CPs always have general decoded replay fallback.
"""
from dataclasses import dataclass,replace
from collections import Counter
from array import array
from itertools import combinations,product,islice
from fractions import Fraction as F
from time import perf_counter
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved
from causal_native_package import u,blob
from pst_memory_bridge import Gate,FIELDS,EVENT_TYPES,event_args
from pst_structured_memory_model import INVALID,event,boundary,Model as MOP
from dynamic_edit_compiler import ABSENT
from pst_structured_memory_fit import schedule,PhysicalRefused
from role_binder_program import (Route,Structure,Model,Snapshot,writer,environment,
    bind_view,binder_from_ports,operand_pool,operation_bank,Op,Port,cursor_dependent,open_reader,type_wire)
from role_old_law import old_definition,endpoints,CrossOverlay,Resources
from role_parametric_operations import Table,fit_all_rates

def _pkey(S,d,i):
    if hasattr(S,'interval_key'):return S.interval_key(d,i)
    return F(S.p(d,i))
def _bounds(x):
    if isinstance(x,tuple)and len(x)==4:return endpoints(((x[0],x[1]),(x[2],x[3])))
    q=F(x)
    if not 0<q<=1:raise ValueError('actual old proper target')
    return q,q

@dataclass(frozen=True)
class Profile:
    matches:tuple
    mismatches:int
    potential:int
    boundaries:int
    support_upper:int
    @property
    def matched(self):return sum(n for p,n in self.matches)
    @property
    def active(self):return self.matched+self.mismatches
    def value(self,alpha,bits,work=None):
        a=F(alpha)
        if not 0<=a<1:raise ValueError('actual positive reserve')
        lo=hi=0
        for p,n in self.matches:
            if work is not None:work.charge(1,kind='role_outward_target_group')
            l,h=_bounds(p)
            lo+=n*ticks(1+a*(1/h-1),bits)[0];hi+=n*ticks(1+a*(1/l-1),bits)[1]
        if self.mismatches:
            l,h=ticks(1-a,bits);lo+=self.mismatches*l;hi+=self.mismatches*h
        return lo,hi
    def ceiling(self,bits,work=None):
        z=0
        for p,n in self.matches:
            if work is not None:work.charge(1,kind='role_outward_saturation')
            l,h=_bounds(p);z+=n*ticks(1/l,bits)[1]
        return min(z,self.support_upper)
    def box_upper(self,l,h,bits,work=None):
        z=0
        for p,n in self.matches:
            if work is not None:work.charge(1,kind='role_outward_gate_box')
            a,b=_bounds(p);z+=n*ticks(1+h*(1/a-1),bits)[1]
        if self.mismatches:
            if l>=1:raise ValueError('positive reserve bracket')
            z+=self.mismatches*ticks(1-l,bits)[1]
        return z

class Acc:
    def __init__(self):self.M=Counter();self.bad=self.potential=self.boundaries=self.U=0
    def add(self,R):
        self.M.update(dict(R.matches));self.bad+=R.mismatches;self.potential+=R.potential;self.boundaries+=1;self.U+=R.support_upper
    def freeze(self):return Profile(tuple(self.M.items()),self.bad,self.potential,self.boundaries,self.U)

def response(S,B,w,W,records):
    if w is None:return Profile((),0,0,1,0)
    if type(w)is not bytes or not w:raise ValueError('actual proper emitted word')
    d,i,e=B.doc,B.pos,B.end;n=min(len(w),e-i);D=Counter();bad=0
    for j in range(n):
        W.charge(1,records+len(D),'role_actual_prefix_response')
        if S.raw[d][i+j]!=w[j]:bad=1;break
        D[_pkey(S,d,i+j)]+=1
    return Profile(tuple(D.items()),bad,n,1,S.upper(d,i,i+n))

def actual_positions(S,route,W,postings=None):
    """One complete causal schedule, existing atom index if valid.
    Stateful typed trigger uses the actual writer/capture recurrence.
    Cursor-dependent triggers require complete model replay instead.
    """
    if route.trigger is not None and cursor_dependent(route.trigger):raise Refused('counterfactual trigger requires complete replay')
    if route.guard is None and route.trigger is None:return range(S.N)
    E,P,I,D0=environment(route)
    if route.trigger is None and postings is not None:
        if postings.T is not S.tape or tuple(postings.O)!=S.O:raise ValueError('actual same public tape postings')
        known=(0,2,3,4,5,7)+( (1,6)if S.M.K==1 else () )
        A=[]
        for j,(l,c)in enumerate(postings.atoms):
            W.charge(1,S.fixed+len(A),'role_actual_public_guard_atoms')
            x=event(S.M,0,l,c)
            if all(i not in known or getattr(x,FIELDS[i])==v for i,v in route.guard.pairs):A.append(j)
        from mop_guard_admission import Support
        m=sum(len(postings.post[j])for j in A);Q=Support(S,'parts',(postings,tuple(A)),m)
        if all(i in known for i,v in route.guard.pairs):return Q.random(W)
        source=Q.iterate(W)
    else:source=range(S.N)
    Z=array('Q');S.phys.admit(8*S.N)
    if route.trigger is None:
        for t in source:
            W.charge(1,S.fixed+len(Z),'role_actual_guard_filter')
            if boundary(route.guard,S.event(t)):Z.append(t)
        return Z
    cap=bytearray();prev=None;prevkey=INVALID;D={};d0=-1
    for t in source: # full raw chronology for actual typed trigger
        d,i=S.locate(t);y=S.raw[d][i]
        if d!=d0:cap.clear();prev=None;prevkey=INVALID;D.clear();d0=d
        cap.append(y);W.charge(1,S.fixed+len(Z)+len(cap)+3*len(D),'role_actual_trigger_scan')
        e=S.event(t)
        if not boundary(route.guard,e):continue
        w=bytes(cap);A0=Snapshot(w,prev,prevkey,None,D,W,S.fixed+len(Z))
        (z,)=route.trigger.run(E,event_args(e),A0,D0.__getitem__,ABSENT,True)
        if z:
            k=writer(route,w,prev,prevkey,e,D);Z.append(t);prev=w;prevkey=k;cap.clear()
    return Z

@dataclass(frozen=True)
class Plan:
    S:Structure
    ports:object=None
    def __post_init__(self):
        if not isinstance(self.S,Structure)or self.S.table.A:raise ValueError('actual empty offered role table skeleton')
        if self.ports is not None:
            A=tuple(self.ports)
            if binder_from_ports(A).wire()!=self.S.binder.wire():raise ValueError('actual exact shared operand projection')
            object.__setattr__(self,'ports',A)

def collect_batch(S,B,plans,W):
    """Pure actual fixed-trajectory readout. The one staged writer
    state, union operand binder, selected calls and prefix responses
    are shared across admitted views, never across different states.
    A resource refusal returns no falsely complete packet.
    """
    A=tuple(plans)
    if not A:return ()
    R=A[0].S.route;rw=R.wire()
    if any(p.S.route.wire()!=rw or not p.S.fixed_trajectory for p in A):raise Refused('actual counterfactual role route needs replay')
    D0={p.wire():p for x in A if x.ports is not None for p in x.ports};ports=tuple(D0[k]for k in sorted(D0))
    master=binder_from_ports(ports)if ports else None;P={p.wire():i for i,p in enumerate(ports)}
    projections=tuple(None if x.ports is None else tuple(P[p.wire()]for p in x.ports)for x in A)
    E=A[0].S.E;params=A[0].S.params.__getitem__
    out=[{}for _ in A];defaults=[{}for _ in A];menus=[{}for _ in A];records=S.fixed+len(A)*3;D={};prevkey=INVALID;d0=-1
    for b in B:
        if b.doc!=d0:D.clear();prevkey=INVALID;d0=b.doc
        e=b.event;w=b.word;prev=b.previous
        k=writer(R,w,prev,prevkey,e,D);X=Snapshot(w,prev,prevkey,None,D,W,records);prevkey=k
        C={};Q={};Y={};args=event_args(e)
        V0=master.run(E,args,X,params,ABSENT,True)if master is not None else ()
        def resp(w):
            if w not in Y:Y[w]=response(S,b,w,W,records+len(Y)+len(Q))
            return Y[w]
        default=resp(A[0].S.default_word(w,prev,e,D))
        for j,p in enumerate(A):
            T=p.S;pr=projections[j]
            if pr is not None:V=bind_view(T.types,tuple(V0[i]for i in pr),T.modes)
            else:
                q=T.binder.wire()
                if q not in C:C[q]=T.binder.run(T.E,args,X,T.params.__getitem__,ABSENT,True)
                V=bind_view(T.types,C[q],T.modes)
            h=V.key;M=out[j].get(h)
            if M is None:
                calls=T.choices(V,W);S.phys.admit(len(h));W.charge(0,records+len(calls)+len(h)+2,'role_actual_new_shape')
                menus[j][h]=calls;M={c:Acc()for c in calls};out[j][h]=M;defaults[j][h]=Acc()
                records+=len(calls)+len(h)+2
            z=defaults[j][h];records+=sum(q not in z.M for q,n in default.matches)
            W.charge(len(default.matches)+1,records,'role_actual_default_group');z.add(default)
            for c,Z in M.items():
                K=T.ops[c.op].wire(),tuple(V.vals[i]for i in c.refs)
                if K not in Q:Q[K]=T.call(c,V,X,e)
                r=resp(Q[K]);records+=sum(p not in Z.M for p,n in r.matches)
                W.charge(len(r.matches)+1,records+len(Q)+len(Y),'role_actual_shared_response_group');Z.add(r)
    W.charge(0,2*records,'role_profile_freeze')
    return tuple(({k:{c:a.freeze()for c,a in M.items()}for k,M in O.items()},
                   {k:a.freeze()for k,a in D1.items()}if R.default is not None else None)for O,D1 in zip(out,defaults))

def offers(route,roots,*,fields=None,extra_ops=(),extra_ports=(),preferred=(),max_ports=None,max_ops=None,work=None):
    """Finite lazy actual operand/operation proposal menu. Roots are
    existing source-born MOP ASTs; optional Bellman inverse/preferred
    typed proposals have identical code and replay authority.
    Cardinality/physical order is an ordering, NOT a semantic prune.
    Other programs, types, route choices and deferred branches open.
    """
    for p in preferred:yield p
    roots=tuple(roots)
    P=operand_pool(roots,route,fields,extra_ports);O=operation_bank(roots,route,extra_ops,allow_off=route.default is not None)
    n=len(P)if max_ports is None else min(max_ports,len(P));m=len(O)if max_ops is None else min(max_ops,len(O))
    if n<0 or m<0:raise ValueError('actual finite offered extent')
    for total in range(1,n+m+1):
        for r in range(max(0,total-m),min(n,total-1)+1):
            k=total-r
            if not 1<=k<=m:continue
            for A in combinations(P,r):
                T={p.sort for p in A};B=None
                for C in combinations(O,k):
                    # A call may repeat any existing role, so type
                    # presence suffices as conservative compatibility.
                    if any(any(t not in T for t in o.args)for o in C):continue
                    if B is None:B=binder_from_ports(A)
                    for V in product((0,1),repeat=r):
                        if work is not None:work.charge(1,kind='role_actual_structure_offer')
                        yield Plan(Structure(route,B,V,C,Table()),A)

def old_cp(S):return S.old_cp if hasattr(S,'old_cp')else S.M.wire()

def replay(cp,S,W,resources=None):
    """Complete actual decoded causal candidate, including new state
    reads/writes. Exact Fraction PST or outward DGR/XCO ratio.
    """
    old=old_cp(S);D=old_definition(old)
    if cp==old:return 0,0
    if cp.startswith(b'RBP1'):base=Model.read(cp).old_cp
    elif cp.startswith(b'XCO1'):base=CrossOverlay.read(cp).old_cp
    elif cp.startswith(b'MOP1'):base=MOP.read(cp).old_cp
    else:raise ValueError('actual installed same-old overlay CP')
    if base!=old:raise ValueError('same actual old CP')
    if isinstance(resources,Resources):
        left=min(resources.seconds,W.end-perf_counter())
        if left<=0:raise Refused('actual replay wall admission')
        resources=replace(resources,seconds=left)
    R=open_reader(cp,resources);lo=hi=0;C={};last=None;last_value=None
    try:
        for d,raw in enumerate(S.raw):
            R.reset()
            for i,y in enumerate(raw):
                W.charge(1,S.fixed+len(C),'role_independent_decoded_full_replay')
                if hasattr(R,'observe_ratio'):_,z=R.observe_ratio(y);a,b=z
                else:
                    p=R.observe(y);q=S.p(d,i);a=b=p/q
                k=a,b
                if D.kind=='dgr':
                    # DGR posterior target intervals may all differ;
                    # no unpriced O(N) rational-key verification cache.
                    if k!=last:last=k;last_value=ticks(a,S.bits)[0],ticks(b,S.bits)[1]
                    z=last_value
                else:
                    z=C.get(k)
                    if z is None:z=ticks(a,S.bits)[0],ticks(b,S.bits)[1];C[k]=z
                lo+=z[0];hi+=z[1]
    finally:
        if hasattr(R,'close'):R.close()
    return lo,hi

def _prefix(old,T):return b'RBP1'+blob(old)+T.prefix()
def _size0(old,T):
    # Avoid copying old DGR/FNG checkpoint merely to price a loss.
    return 4+len(u(len(old)))+len(old)+len(T.prefix())+len(blob(Table().wire()))+2

def fit(S,route,plans,W,*,postings=None,positions=None,incumbent=0,cp_cap=None,
        replay_resources=None,progress=None,batch_contract=1,seed_tickets=()):
    """One actual source route. Caller same-old directed incumbent.
    Optional batch_contract is an actual simultaneous-memory offer,
    default one direct view (no unpriced parallel retention).
    Actual source saturation and group work rank gate searches.
    """
    if type(incumbent)is not int or incumbent<0 or type(batch_contract)is not int or batch_contract<1:raise ValueError('actual resource/score contract')
    old=old_cp(S);scale=1<<S.bits;best=incumbent;winner=None;stats=Counter();status='complete actual visited finite fixed-bank role menu; cheaper unvisited bank subsets/other structures unresolved';upper=incumbent
    try:
        Q=actual_positions(S,route,W,postings)if positions is None else positions
        # positions override is trusted existing COMPLETE same-route
        # causal schedule, never an arbitrary observed target slice.
        U=S.guard_upper(Q);B=schedule(S,Q,W)
        cap=len(old)+max(0,(U-incumbent-1)//(8*scale))
        if cp_cap is not None:cap=min(cap,cp_cap)
        it=iter(plans)
        while True:
            A=tuple(islice(it,batch_contract))
            if not A:break
            K=[]
            for p in A:
                stats['offered']+=1
                if p.S.route.wire()!=route.wire():raise ValueError('actual shared source route')
                if not p.S.fixed_trajectory:stats['counterfactual_deferred']+=1;continue
                f=_size0(old,p.S)
                if f>cap or U-8*scale*(f-len(old))<=best:stats['raw_code_excluded']+=1;continue
                K.append(p)
            if not K:continue
            W.charge(0,S.fixed,'role_batch_admission');S.phys.admit()
            profiles=collect_batch(S,B,K,W);rank=[]
            for j,(P,D)in enumerate(profiles):
                T=K[j].S;f=_size0(old,T)
                a=sum(max((0 if D is None else D[k].ceiling(S.bits,W),*(z.ceiling(S.bits,W)for z in A0.values())))for k,A0 in P.items())
                v=a-8*scale*(f-len(old));upper=max(upper,v)
                if v<=best:stats['profile_excluded']+=1;continue
                cost=sum(1+len(z.matches)for A0 in P.values()for z in A0.values())+sum(1+len(z.matches)for z in D.values())if D is not None else sum(1+len(z.matches)for A0 in P.values()for z in A0.values())
                rank.append((F(v-best,max(1,cost)),j))
            for _,j in sorted(rank,key=lambda x:(-x[0],x[1])):
                T=K[j].S;P,D=profiles[j];prefix=_prefix(old,T)
                def encode(table,b,a):return prefix+blob(table.wire())+Gate(b,a).wire()
                # Reserve actual named full-byte verification work
                # before gate search; wall/native memory from explicit
                # caller replay_resources, no guessed seconds/byte.
                if W.cap-W.n<S.N:raise Refused('actual decoded replay work admission')
                wc=W.cap
                if wc!=float('inf'):W.cap=wc-S.N
                try:R=fit_all_rates(P,S.bits,W,len(old),len(prefix),encode,cap,True,best,seed_tickets,D)
                finally:W.cap=wc
                stats['gate_boxes']+=R.nodes;stats['gate_points']+=R.points
                if R.upper is None:status='resource/precision partial: unresolved gate upper'
                else:upper=max(upper,R.upper)
                if not R.complete:stats['gate_partial']+=1;status='resource partial: rate/row search'
                if R.cp is None:continue
                cp=R.cp;M=Model.read(cp);small=M.compact()
                if len(small)<len(cp):cp=small
                resources=replay_resources(W,S)if replay_resources is not None else None
                if hasattr(S,'interval')and resources is None:stats['replay_deferred']+=1;status='resource partial: native replay contract';continue
                l,h=replay(cp,S,W,resources);a,b=R.raw
                if h<a or b<l:raise AssertionError('actual role source profiles and replay intervals disjoint')
                f=8*scale*(len(cp)-len(old));lo=max(l,a)-f;hi=min(h,b)-f
                if lo>best:
                    best=lo;winner=cp;stats['verified_incumbents']+=1
                    if progress is not None:progress(cp,dict(paid_lower=lo,paid_upper=hi,cp_bytes=len(cp),bits=S.bits,roles=len(M.S.table.A),bank=len(M.S.ops)))
            del profiles
    except (Refused,Unresolved,MemoryError,RecursionError)as e:status='resource partial: '+(str(e)or type(e).__name__)
    if stats['counterfactual_deferred']:status='resource/semantic partial: counterfactual candidates require actual replay'
    return winner,dict(paid_lower=best,visited_upper=max(best,upper),global_safe_upper=S.raw_upper,
        status=status,bits=S.bits,stats=dict(stats),work=W.n,peak_named=W.peak)

def evaluate(S,cps,W,incumbent=0,cp_cap=None,replay_resources=None,progress=None):
    """General actual source authority for candidate-dependent trigger,
    cursor, arbitrary shared XCL effects. No frozen-state row pruning.
    Finite complete candidate CP offer only; other programs unresolved.
    """
    best=incumbent;win=None;old=old_cp(S)
    try:
        for cp in cps:
            if cp_cap is not None and len(cp)>cp_cap:continue
            if W.cap-W.n<S.N:raise Refused('actual decoded replay not admitted')
            R=replay_resources(W,S)if replay_resources is not None else None
            if hasattr(S,'interval')and R is None:raise Refused('actual old native replay contract')
            l,h=replay(cp,S,W,R);f=8*(1<<S.bits)*(len(cp)-len(old))
            if l-f>best:
                best=l-f;win=cp
                if progress is not None:progress(cp,dict(paid_lower=best,paid_upper=h-f,cp_bytes=len(cp),bits=S.bits))
    except (Refused,Unresolved,MemoryError,RecursionError)as e:return win,best,'resource partial: '+(str(e)or type(e).__name__)
    return win,best,'complete actual offered CPs, other structures unresolved'
