"""Resource-aware multi-head deployment selector. Exact positive block,
reachable copy quotient, outgoing sum quotient, optional minimal signed
lattice, and packed history. Price read groups with actual reused row
differences; no unbudgeted lattice probe when positive plans suffice.
"""
from time import perf_counter
from collections import Counter
import pretrain_native_shared_lattice_stack_20261231 as S
import pretrain_native_shared_lattice_20261231 as C
import pretrain_native_shared_lattice_deploy_20261231 as D
import pretrain_native_relative_kernel_20261231 as W
import pretrain_native_relative_packed_20261231 as P
import pretrain_native_fresh_lexical_20261231 as L

def positive_update(M,H):
    G=W.Growth(M);E=[];V=set()
    for i,row in enumerate(M.P):
        g=G.where[i]
        for j,w in row:
            if G.unit[g] and G.where[j]==g:continue
            E.append((j,w));V.add(j)
    u=max(map(len,M.U),default=0)
    return H*(M.A*(sum(1+(w!=1) for j,w in E)+len(V)+u)+2*u)
def signed_update(M,H):
    return H*(M.A*sum(1+(abs(w)!=1) for r in M.P for j,w in r)+max(map(len,M.U),default=0))
def forests(M,groups,total_first,max_read_cache_records):
    F=tuple(S.ReadForest(M,q,max_read_cache_records,total_first) for q,n in groups);ops=0
    for (q,n),a in zip(groups,F):
        # For total+first lanes, conversion cost <= distinct static
        # row+prior signatures. Actual additional equalities may save.
        conv=M.A*len({(M.R[i],M.prior[i]) for i in q}) if total_first else 0
        ops+=n*(a.info['tree_core_ops']+conv)
    return F,ops
class Prepared:
    def __init__(self,state,F,groups,meta):
        self.state=state;self.F=F;self.groups=groups;self.meta=meta;self.reset_bytes=0;self.reset_field_records=0
    def step(self,k,y):self.state.step(k,y)
    def read_group(self,g):
        q=self.groups[g][0]
        return self.F[g].execute(self.state) if self.F is not None else tuple(self.state.counts(i) for i in q)
    def reset(self):
        # Independent documents, same immutable compiler/horizon.
        # Explicit buffer reset, no old history retained or leaked in
        # later snapshot. Signed offsets need encoded zero, not zeros.
        o=self.state
        if isinstance(o,D.Packed):
            for i in range(o.M.n):
                for c in range(o.M.A):o._put(i,c,0)
            self.reset_field_records+=o.M.n*o.M.A
        else:o.buf[:]=b'\0'*len(o.buf);self.reset_bytes+=len(o.buf)
        o.t=0
    def report(self):return dict(plan=self.meta,state=self.state.report(),reset_bytes=self.reset_bytes,reset_field_records=self.reset_field_records)

def compile_heads(models,H,groups,max_state_bytes=None,max_model_bytes=None,max_core_ops=None,prefer='core',
                  max_read_cache_records=None,probe_lattice=False,max_basis_records=None,max_generator_records=None,max_lattice_ops=None,
                  max_range_records=None,max_range_ops=None,total_updates=None):
    """groups=(tuple(stacked query IDs), number of calls), H maximum
    live history; total_updates can cover independent reset docs. Core
    counts declared integer operation upper (not physical tariff).
    """
    t=perf_counter();V=tuple(models);X,off=S.stack_positive(V);groups=tuple((tuple(q),n) for q,n in groups)
    if type(H) is not int or H<0 or any(not q or type(n) is not int or n<0 or any(type(i) is not int or not 0<=i<X.Q for i in q) for q,n in groups):raise ValueError('consumer')
    T=H if total_updates is None else total_updates
    if type(T) is not int or T<0:raise ValueError('total updates')
    Q=sum(len(q)*n for q,n in groups);R0=[];meta=dict(query_groups=len(groups),query_count=Q,horizon=H,total_updates=T)
    representations=[('block',X)]
    try:
        Z,z=S.positive_copy(X);representations.append(('copy',Z));meta['copy']=z
    except L.Limit as e:meta['failed_copy']=str(e)
    def insert(a,m,F=None,proof=None,range0=None,mode=None):
        ok=(max_state_bytes is None or a['state_bytes']<=max_state_bytes) and (max_model_bytes is None or a['model_bytes']<=max_model_bytes) and (max_core_ops is None or a['core_ops_upper']<=max_core_ops)
        a=a|dict(admitted=ok);R0.append((a,m,F,proof,range0,mode))
    # Both actual positive graphs, trim/sum-lump and history choices.
    for name,M in representations:
        B,p=P.representation_plans(M,H,Q)
        for a,m in B:
            if a['backend']=='packed':
                F,c=forests(m,groups,True,max_read_cache_records);a=a|dict(core_ops_upper=positive_update(m,T)+c)
            else:F=None # previous count bound Q*H*..., update raw bit writes separately
            insert(a|dict(family=name),m,F)
    # No expensive signed lattice probe if admitted positive solution
    # already exists unless caller declares it relevant. A cap failure
    # may justify additional exact representation search.
    if probe_lattice or not any(a['admitted'] for a,*_ in R0):
        s=perf_counter()
        try:
            K,b=S.positive_kernels(V);M,_,st=S.stack(K);L0,l,cert=C.compile_lattice(M,max_basis_records,max_generator_records,max_lattice_ops)
            proof=D.WidthProof(L0);r=proof.coarse(H);F,c=forests(L0,groups,False,max_read_cache_records);core=signed_update(L0,T)+c
            wire=len(C.pack(L0));bs=D.state_upper(L0,H,r,'coarse')
            insert(dict(family='lattice',backend='lattice',representation='minimal_integer',model_bytes=wire,state_bytes=bs,core_ops_upper=core,states=L0.n),L0,F,proof,r,'coarse')
            meta['lattice']=l|dict(structural=b,stack=st,width_proof=proof.meta,seconds=perf_counter()-s)
            if max_range_ops is not None and ((max_state_bytes is not None and bs>max_state_bytes) or prefer=='memory') and (max_model_bytes is None or wire<=max_model_bytes) and (max_core_ops is None or core<=max_core_ops):
                t0=perf_counter()
                try:
                    rr,q=proof.exact(H,max_range_records,max_range_ops);bb=D.state_upper(L0,H,rr,'exact')
                    insert(dict(family='lattice',backend='lattice',representation='minimal_integer_exact_range',model_bytes=wire,state_bytes=bb,core_ops_upper=core,states=L0.n),L0,F,proof,rr,'exact');meta['exact_range']=q
                except L.Limit as e:meta['failed_range']=dict(reason=str(e),seconds=perf_counter()-t0)
        except L.Limit as e:meta['failed_lattice']=dict(reason=str(e),seconds=perf_counter()-s)
    A=[x for x in R0 if x[0]['admitted']]
    if not A:raise L.Limit('no admitted shared head representation')
    if prefer=='core':key=lambda x:(x[0]['core_ops_upper'],x[0]['model_bytes']+x[0]['state_bytes'],x[0]['family'],x[0]['backend'])
    elif prefer=='memory':key=lambda x:(x[0]['state_bytes'],x[0]['model_bytes'],x[0]['core_ops_upper'],x[0]['family'])
    elif prefer=='code':key=lambda x:(x[0]['model_bytes'],x[0]['state_bytes'],x[0]['core_ops_upper'],x[0]['family'])
    else:raise ValueError('declared preference')
    a,m,F,proof,r,mode=min(A,key=key)
    if a['backend']=='packed':o=P.Packed(m,H,max_state_bytes)
    elif a['backend']=='history':o=P.History(m,H,max_state_bytes)
    else:o=D.Packed(m,H,proof,r,mode,max_state_bytes)
    return Prepared(o,F,groups,meta|dict(plans=tuple(x[0] for x in R0),chosen=a,
                                       selected_read_forests=None if F is None else tuple(a.info for a in F),
                                       seconds=perf_counter()-t)),off
