"""Exact all-use discrete relative-operator edits. Common positive
quotient then signed sparse delta or direct recurrence on exogenous
teacher-forced key/value/query/target tape. Complete normalized score
and actual deployed wire, no local lag-gradient surrogate.
"""
from collections import defaultdict,Counter
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_relative_kernel_20261231 as C
import pretrain_native_relative_packed_20261231 as P0
from pretrain_native_conditioned_batch_20261231 import power_terms,compare_scores
import pretrain_native_fresh_lexical_20261231 as L

def rowdiff(a,b):
    D=dict(b)
    for i,w in a:D[i]=D.get(i,0)-w
    return tuple(sorted((i,w) for i,w in D.items() if w))
def rowsdiff(a,b):return tuple(rowdiff(x,y) for x,y in zip(a,b))
def has(V):return any(V)
def add(D,j,v,w,A):
    a=D.get(j)
    if a is None:a=[0]*A;D[j]=a
    if w==1:
        for k,x in enumerate(v):a[k]+=x
        return A
    for k,x in enumerate(v):a[k]+=w*x
    return 2*A
def freeze(D):
    return {j:tuple(v) for j,v in D.items() if has(v)}
def propagate(D,X,P,A,restrict=None):
    ops=0
    it=X.keys() if restrict is None else (i for i in restrict if i in X)
    for i in it:
        for j,w in P[i]:ops+=add(D,j,X[i],w,A)
    return ops
def injection(D,U,k,y,A):
    if k is None:return 0
    z=0
    for j,w in U[k]:
        a=D.get(j)
        if a is None:a=[0]*A;D[j]=a
        a[y]+=w;z+=1
    return z
def advance(M,X,k,y):
    D={};ops=propagate(D,X,M.P,M.A)+injection(D,M.U,k,y,M.A)
    Y=freeze(D)
    if any(x<0 for v in Y.values() for x in v):raise ArithmeticError('positive replay')
    return Y,ops
def read(M,X,q):
    y={0:list(M.prior[q])};ops=0
    for i,w in M.R[q]:
        if i in X:ops+=add(y,0,X[i],w,M.A)
    return tuple(y[0]),ops
def combine(X,D,A):
    V={i:list(v) for i,v in X.items()};ops=0
    for i,v in D.items():ops+=add(V,i,v,1,A)
    Y=freeze(V)
    if any(x<0 for v in Y.values() for x in v):raise ArithmeticError('delta reconstruct')
    return Y,ops
def support_cost(P,S,A):
    n=0;dest=set()
    for i in S:
        for j,w in P[i]:n+=A*(1+(w!=1));dest.add(j)
    return n,dest
def head_cost(R,S,A):return sum(A*(1+(w!=1)) for i,w in R if i in S)

class Candidate:
    def __init__(self,base,M):
        self.M=M;self.dP=rowsdiff(base.P,M.P);self.dU=rowsdiff(base.U,M.U);self.dR=rowsdiff(base.R,M.R)
        self.changed=tuple(i for i,R in enumerate(self.dP) if R);self.dprior=tuple(tuple(y-x for x,y in zip(a,b)) for a,b in zip(base.prior,M.prior))
        self.X={};self.mode='delta';self.steps=Counter();self.ops=0;self.conversion_records=0;self.comparison_records=0
        self.peak_records=0;self.peak_integer_bits=0;self.edits=(sum(map(len,self.dP)),sum(map(len,self.dU)),sum(map(len,self.dR)))
    def costs(self,B,B1,k,q,state_support):
        m=self.M;A=m.A;a,S=support_cost(m.P,state_support,A);b,T=support_cost(self.dP,set(self.changed)&B.keys(),A)
        U=() if k is None else self.dU[k];S|=T|{j for j,w in U}
        return a+b+len(U)+sum(bool(x) for x in self.dprior[q])+head_cost(self.dR[q],B1,A)+head_cost(m.R[q],S,A)
    def direct_cost(self,S,k,q):
        m=self.M;A=m.A;u=() if k is None else m.U[k];x,R=support_cost(m.P,S,A);R|={j for j,w in u}
        return x+len(u)+head_cost(m.R[q],R,A)
    def step(self,B,B1,Y,k,y,q,adaptive=True):
        m=self.M;A=m.A;M=self.X
        if self.mode=='direct' and adaptive:
            cr=self.direct_cost(M,k,q);lower=self.costs(B,B1,k,q,set())
            # Only consider a conversion if even the zero-delta lower
            # proxy can beat direct. Tuple comparison/scan still charged
            # separately: not a physical time theorem.
            if lower<cr:
                U=M.keys()|B.keys();V={i for i in U if M.get(i)!=B.get(i)};self.comparison_records+=A*len(U)
                cd=self.costs(B,B1,k,q,V)+A*len(V)
                if cd<cr:
                    M={i:tuple(x-y for x,y in zip(M.get(i,(0,)*A),B.get(i,(0,)*A))) for i in V}
                    self.ops+=A*len(V);self.conversion_records+=A*len(V);self.X=M;self.mode='delta';self.steps['switch_to_delta']+=1
        if self.mode=='delta':
            cd=self.costs(B,B1,k,q,M);cr=self.direct_cost(B.keys()|M.keys(),k,q)+A*len(M)
            # Exact current nonnegative/signed support upper includes
            # conversion arithmetic and candidate head. Both future
            # possibilities allowed; no lock-in or guessed threshold.
            if adaptive and cr<cd:
                X,z=combine(B,M,A);self.conversion_records+=A*(len(B)+len(M));self.ops+=z;self.mode='direct';self.X=X;M=X;self.steps['switch_to_direct']+=1
            else:
                D={};z=propagate(D,M,m.P,A)+propagate(D,B,self.dP,A,self.changed)+injection(D,self.dU,k,y,A)
                X=freeze(D);self.X=X;self.ops+=z;self.steps['delta']+=1
                if not X:self.steps['zero_delta']+=1
                if not X and not any(self.dprior[q]) and all(i not in B1 for i,w in self.dR[q]):
                    self.steps['read_reuse']+=1;self._peak();return Y
                v=list(Y)
                for i,w in enumerate(self.dprior[q]):
                    if w:v[i]+=w;self.ops+=1
                yy={0:v}
                for i,w in self.dR[q]:
                    if i in B1:self.ops+=add(yy,0,B1[i],w,A)
                for i,w in m.R[q]:
                    if i in X:self.ops+=add(yy,0,X[i],w,A)
                v=tuple(yy[0]);self._peak()
                if any(x<=0 for x in v):raise ArithmeticError('proper delta read')
                return v
        X,z=advance(m,M,k,y);self.ops+=z;v,z=read(m,X,q);self.ops+=z;self.steps['direct']+=1;self.X=X;self._peak()
        if adaptive:
            self.comparison_records+=A*max(len(X),len(B1))
            if X==B1:self.mode='delta';self.X={};self.steps['coalesced']+=1
        return v
    def _peak(self):
        self.peak_records=max(self.peak_records,len(self.X)*self.M.A)
        self.peak_integer_bits=max(self.peak_integer_bits,sum(abs(x).bit_length()+1 for v in self.X.values() for x in v))
    def report(self):return dict(edits=self.edits,steps=dict(self.steps),core_ops=self.ops,conversion_records=self.conversion_records,
                                 compared_coordinate_lanes=self.comparison_records,peak_records=self.peak_records,peak_signed_integer_bits=self.peak_integer_bits)

def materialized_score(factors,bits):
    # Reuse audited exact globally-conditioned product algebra (here
    # individual numerator/denominator already proper normalized).
    return power_terms(((F(n,d),c) for (n,d),c in factors.items()),bits)
def compare(a,b,max_precision_bits=None,max_product_bits=None):
    return compare_scores(a,b,max_precision_bits,max_product_bits)['order']
def score_tape(models,tape,adaptive=True,use_quotient=True,max_state_bytes=None,max_model_bytes=None,max_deployed_core_ops=None,
               require_polynomial=False,max_precision_bits=None,max_product_bits=None,return_probabilities=False,candidate_mode='auto'):
    """Complete supplied finite-neighborhood exact evaluation and code
    price. Each record (key,value,query,target); target does not change
    state until caller's next exogenous input. Common quotient exact
    for all candidates. No global architecture optimizer asserted.
    """
    t=perf_counter();models=tuple(models);tape=tuple(tape);base=models[0];H=len(tape)
    if candidate_mode not in ('auto','direct','delta'):raise ValueError('candidate backend')
    adaptive=adaptive and candidate_mode=='auto'
    for k,y,q,z in tape:
        base.check_event(k,y);base.check_query(q)
        if type(z) is not int or not 0<=z<base.A:raise ValueError('observed next target')
    # Each candidate's deployable representation is independently
    # chosen under actual physical wire and state/consumer contract.
    admissible=[];deployed=[];old_indices=[]
    for i,m in enumerate(models):
        trim,_=C.trim(m);g=C.Growth(trim)
        if require_polynomial and not g.polynomial:continue
        try:
            # Plan only, no allocation of every candidate state buffer.
            V,meta=P0.representation_plans(m,H,H,max_state_bytes,max_model_bytes,max_deployed_core_ops)
            if not V:continue
            z,chosen=min(V,key=lambda x:(x[0]['model_bytes'],x[0]['state_bytes'],x[0]['core_ops_upper'],x[0]['representation'],x[0]['backend']))
            deployed.append(dict(index=i,model=chosen,wire=C.pack(chosen),plan=z,planning=meta));admissible.append(m);old_indices.append(i)
        except L.Limit:continue
    if not admissible:return dict(status='no admitted model',winner=None,seconds=perf_counter()-t)
    if 0 not in old_indices:raise L.Limit('incumbent not admitted under declared constraints')
    M,q=C.common_quotient(admissible) if use_quotient else (C.align(admissible),None)
    incumbent=M[0];D=[Candidate(incumbent,m) for m in M[1:]]
    if candidate_mode=='direct':
        for a in D:a.mode='direct'
    X={};ops=0;counts=[Counter() for _ in M];prob=[[] for _ in M];peak=0;peak_bits=0
    for k,y,g,z in tape:
        B1,n=advance(incumbent,X,k,y);ops+=n;Y,n=read(incumbent,B1,g);ops+=n
        V=[Y]+[a.step(X,B1,Y,k,y,g,adaptive) for a in D]
        for i,v in enumerate(V):
            den=sum(v);num=v[z]
            if num<=0 or not num<=den:raise ArithmeticError('proper likelihood')
            f=F(num,den);counts[i][(f.numerator,f.denominator)]+=1
            if return_probabilities:prob[i].append(f)
            ops+=len(v)
        X=B1;peak=max(peak,len(X)*incumbent.A);peak_bits=max(peak_bits,sum(x.bit_length() for v in X.values() for x in v))
    scores=tuple(materialized_score(c,8*len(dep['wire'])) for c,dep in zip(counts,deployed));w=0
    for i in range(1,len(scores)):
        if compare(scores[i],scores[w],max_precision_bits,max_product_bits)==1:w=i
    unclear=[]
    for i,s in enumerate(scores):
        if i==w:continue
        r=compare(s,scores[w],max_precision_bits,max_product_bits)
        if r is None or r==1 or r==0 and i<w:unclear.append(old_indices[i])
    return dict(candidate_mode=candidate_mode,status='certified' if not unclear else 'unresolved',winner=old_indices[w] if not unclear else None,incumbent_witness=old_indices[w],
                unresolved=tuple(unclear),admitted=tuple(old_indices),deployed=deployed,quotient=q,scores=scores,probabilities=tuple(map(tuple,prob)) if return_probabilities else None,
                exact_score_records=sum(map(len,counts)),exact_score_integer_bits=sum(n.bit_length()+d.bit_length()+c.bit_length() for D0 in counts for (n,d),c in D0.items()),
                reference_and_score_ops=ops,candidate_reports=tuple(a.report() for a in D),reference_peak_records=peak,
                reference_peak_integer_bits=peak_bits,seconds=perf_counter()-t)

def direct_tape(M,tape):
    """Independent full sparse replay comparator, same actual semantics."""
    X={};out=[];ops=0
    for k,y,q,z in tape:
        X,n=advance(M,X,k,y);ops+=n;v,n=read(M,X,q);ops+=n;out.append(F(v[z],sum(v)));ops+=len(v)
    return tuple(out),ops

def single_edits(M,max_weight,include_edges=True,include_features=True):
    """Complete one-cell neighborhood over declared integer coefficient
    domain; no arbitrary chosen mask. Iterator only, caller budgets
    generation and exact evaluation. State birth candidates may be
    supplied as arbitrary Models, aligned internally.
    """
    if type(max_weight) is not int or max_weight<0:raise ValueError('weight domain')
    if any(w>max_weight for J in (M.P,M.U,M.R) for r in J for i,w in r):raise ValueError('incumbent outside declared weight domain')
    for role,J in (('P',M.P),('U',M.U),('R',M.R)):
        if role=='P' and not include_edges or role!='P' and not include_features:continue
        for i,r in enumerate(J):
            D=dict(r)
            for j in range(M.n):
                old=D.get(j,0)
                for w in range(max_weight+1):
                    if w==old:continue
                    V=dict(D)
                    if w:V[j]=w
                    else:V.pop(j,None)
                    new=list(J);new[i]=tuple(sorted(V.items()));args=dict(P=M.P,U=M.U,R=M.R,prior=M.prior);args[role]=tuple(new)
                    yield (role,i,j,old,w),C.Model(**args)
