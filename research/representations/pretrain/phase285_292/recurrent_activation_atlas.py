"""Causal no-first-divergence masks and paid all-head upper.

Declared source: fixed append-only actual chronological input, and
same complete exact observer bank. If every candidate operation is
identity on the corresponding BASELINE prefix of a frame then its
actual graph and public handle map never depart from baseline, by
induction on events. Never infer activation merely from witnessed
proposal count. A changed source frame gets PERFECT target probability;
unaffected frames keep full old observer signature but free arbitrary
proper head. Covers all newly fitted readout coarsenings of this bank,
not unknown new patterns or changed raw input provider.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from recurrent_answer_trace import TraceResult,route_laws
from recurrent_raw_context import append_templates
from persistent_incidence_memory import Spec
from latent_rule_provenance import Arena
from pst_exposure_upper import Stats,mixture_upper
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused,ticks

REFUSALS=(Refused,WorkRefused,MemoryError,RecursionError)


def _parts(K,r):
    """Only proved unguarded insert-preserving candidate syntax gets
    finer mask. Everything else falls back to actual route presence.
    Baseline append must remain exactly once; extra guards/retire/fresh/
    arbitrary transaction may be active regardless of raw equality.
    """
    P=K.program;t=P.templates[K.routes[r]];a=append_templates(K.schema)[r]
    if t==a:return ()
    if t.arg_types!=a.arg_types or t.outputs or t.fresh_count:return None
    I=[i for i,s in enumerate(t.steps)if s==a.steps[0]]
    if len(I)!=1:return None
    j=I[0];Q=[]
    for i,s in enumerate(t.steps):
        if i==j:continue
        if s.guards or s.tag not in(2,5):return None
        if s.tag==2:Q.append(('merge',s.args))
        else:Q.append(('rewrite',i>j,P.rewrites[s.args[0]],s.args[1]))
    return tuple(Q)


def _different(op,r,p,args,L):
    """Apply actual rewrite rule to one earlier occurrence identity,
    using typed context-local nonnegative handle IDs. All baseline
    vertices live; source multiplicity positive. Local difference may
    cancel across occurrences, so any difference is conservative.
    """
    # Rewrite.outputs needs actual Spec only for unmatched identity.
    # Implement the exact ordered rule choice without manufacturing
    # a Spec; unmatched keep/delete semantics explicit.
    D=None
    for rule in op.rules:
        L.charge(1+len(rule.tests))
        if rule.source==r and all(t.match(p,args)for t in rule.tests):
            D=rule.outputs;break
    if D is None:return not op.keep
    if len(D)!=1:return True
    s,c=D[0]
    if c!=1 or s.route!=r or len(s.ports)!=len(p):return True
    return any((p[x.index]if x.kind==0 else args[x.index])!=v for x,v in zip(s.ports,p))


@dataclass(frozen=True)
class Mask:
    owner:object
    K:object
    changed:int
    fine:bool


class ActivationAtlas:
    """Retain actual owner append-only full observer source. Generate
    conservative exact support masks without re-running any PGM.
    Cached masks keyed by resolved physical operation semantics,
    never caller proposal ID. On optional finer-scan refusal use
    weaker actual trigger-route presence for this operation.
    """
    def __init__(self,C):
        # C is AnswerChart from same immutable actual complete trace.
        R=C.R;K=C.K;T=R.owner.T
        if not isinstance(R,TraceResult)or not T.sealed or len(R.rows)!=len(T.frames)or K.program.spec!=Spec.from_schema(T.S)or any(K.program.templates[j]!=a for j,a in zip(K.routes,append_templates(T.S))):raise ValueError('actual complete fixed append-only baseline chart')
        self.C=C;self.T=T;self.K=K;self.L=C.L;self.W=C.W;self.A=Arena(self.L);self.cache={};self.upper_cache={};self.presence=defaultdict(int);self.post=defaultdict(list);self.frames=[];self.rows=[];self.raw=[];self.base_groups={};self.group_U={};self.stats=Counter()
        try:
            for i,(f,s,y,b,inv) in enumerate(zip(T.frames,R.rows,C.Y,C.By,C.inv)):
                self.A.add(3+len(s));k=tuple(s);self.rows.append((k,y,inv));self.raw.append(ticks(1/b[0],C.bits)[1]);I={};A=[]
                E=f.events[:f.prior_n]if R.prior_only else f.events
                for e in E:
                    v=tuple(I.setdefault((p.namespace,w),len(I))for p,w in zip(T.S.routes[e.route].ports,e.values));self.A.add(2+len(v));A.append((e.route,v));self.W.charge(1+len(v),kind='actual append-only causal activation tape')
                self.frames.append(tuple(A))
                for r in dict.fromkeys(r for r,v in A):
                    if r not in self.presence:self.A.add(2+(C.N+63)//64)
                    self.presence[r]|=1<<i;self.A.add(1);self.post[r].append(i)
            self.A.add(2*C.N)
            for k,y,j in self.rows:
                d=self.base_groups.get(k)
                if d is None:self.A.add(3+len(k));d=Stats(C.S);self.base_groups[k]=d
                if y not in d.D:self.A.add(2)
                d.add(y,1,j)
            self.group_U={k:mixture_upper(d,C.bits)[0]for k,d in self.base_groups.items()}
            self.base_free=sum(self.group_U.values());self.total_raw=sum(self.raw)
            self.base_upper=min(C.raw_ceiling,self.base_free)
            self.A.add(2);self.upper_cache[0]=self.base_upper
        except BaseException:self.close();raise
    def close(self):
        self.cache.clear();self.upper_cache.clear();self.presence.clear();self.post.clear();self.frames.clear();self.rows.clear();self.raw.clear();self.base_groups.clear();self.group_U.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

    def _scan(self,r,p):
        k=(r,p);z=self.cache.get(k)
        if z is not None:return z,True
        mask=0
        try:
            for i in self.post[r]:
                if p[0]=='merge':
                    q=p[1]
                    for t,v in self.frames[i]:
                        self.W.charge(1+len(q),kind='actual first-divergence merge condition')
                        if t==r and any(v[j]!=v[q[0]]for j in q[1:]):mask|=1<<i;break
                else:
                    _,after,op,refs=p;old=[]
                    # Fixed actual append-only history; before/after
                    # raw append position included exactly.
                    for t,v in self.frames[i]:
                        if after:old.append((t,v))
                        if t==r:
                            args=tuple(v[j]for j in refs);self.W.charge(1+len(old),kind='actual first-divergence occurrence support')
                            if any(_different(op,s,w,args,self.L)for s,w in old):mask|=1<<i;break
                        if not after:old.append((t,v))
            self.A.add(3+(self.C.N+63)//64);self.cache[k]=mask;self.stats['fine_masks']+=1;return mask,True
        except REFUSALS:
            self.stats['fine_refused']+=1
            return self.presence.get(r,0),False

    def mask(self,K,*,reads=None):
        B=self.K;T=self.T
        if K.schema.wire()!=B.schema.wire()or K.schema.G.wire()!=B.schema.G.wire()or K.schema.bank.wire()!=B.schema.bank.wire()or K.groups or K.program.spec.ports[:len(B.program.spec.ports)]!=B.program.spec.ports or K.program.modulus!=B.program.modulus:raise ValueError('actual same frozen raw causal provider and observer arithmetic')
        # U over all coarsenings of actual complete baseline reads.
        # No unknown new observer or remapped source definition allowed.
        R=self.C.R.reads if reads is None else tuple(reads)
        if any(r not in self.C.R.reads or K.program.patterns[r.pattern]!=B.program.patterns[r.pattern]for r in R):raise ValueError('actual same fixed observer bank only')
        U=route_laws(K);V=route_laws(B);mask=0;fine=True
        for r,(a,b) in enumerate(zip(U,V)):
            if a==b:continue
            P=_parts(K,r)
            if P is None:mask|=self.presence.get(r,0);fine=False;continue
            for p in P:
                x,ok=self._scan(r,p);mask|=x;fine&=ok
        return Mask(self,K,mask,fine)

    def _upper(self,mask):
        """Per-frame perfect affected + free shared unaffected rows.
        Removing actual subset count and inverse-base moments does
        not assert a nonneutral head in affected rows. Optional cache
        never narrows on uncertainty.
        """
        u=self.upper_cache.get(mask)
        if u is not None:return u
        H=Arena(self.L);D={};raw=0
        try:
            # Choose actual smaller touched side. Sparse edit removes
            # identical integer inverse moments only in affected groups;
            # dense edit reconstructs remaining groups from complement.
            # Both produce the SAME upper, not a heuristic cutoff.
            n=mask.bit_count();subtract=n<=self.C.N-n
            q=mask if subtract else ((1<<self.C.N)-1)^mask
            raw=0 if subtract else self.total_raw
            while q:
                m=q&-q;i=m.bit_length()-1;q^=m;k,y,j=self.rows[i];self.W.charge(1,kind='actual affected/remaining signature moment')
                raw+=self.raw[i]if subtract else -self.raw[i]
                d=D.get(k)
                if d is None:
                    H.add(2+len(k))
                    if subtract:
                        h=self.base_groups[k];H.add(2*len(h.D));d=h.copy()
                    else:d=Stats(self.C.S)
                    D[k]=d
                if y not in d.D and not subtract:H.add(2)
                d.add(y,-1 if subtract else 1,-j if subtract else j)
            unchanged=self.base_free-sum(self.group_U[k]for k in D)if subtract else 0
            u=min(self.C.raw_ceiling,raw+unchanged+sum(mixture_upper(d,self.C.bits)[0]for d in D.values()))
            try:self.A.add(2+(self.C.N+63)//64);self.upper_cache[mask]=u
            except REFUSALS:pass
            return u
        finally:H.close()

    def upper(self,M,fee_floor=0,*,required=0):
        if not isinstance(M,Mask)or M.owner is not self or type(fee_floor)is not int:raise ValueError('actual same activation owner and certified code-bit ticks')
        try:raw=self._upper(M.changed);fine=M.fine
        except REFUSALS:raw=self.C.raw_ceiling;fine=False
        return dict(upper=raw,paid_upper=raw-fee_floor,excluded=raw-fee_floor<=required,affected=M.changed.bit_count(),fine=fine,scope='same actual append-only provider and complete observer bank; all readout coarsenings')

    def screen(self,K,fee_floor=0,*,required=0,reads=None):
        m=self.mask(K,reads=reads)
        return self.upper(m,fee_floor,required=required)
