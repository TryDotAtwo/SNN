"""Exact expected tied native cell counts and full discrete edit replay.
For finite independent operation trees with fixed observed evidence factors.
All trainable native uses must be explicit Branch nodes, not hidden in
Leaf priors. Tied groups supplied by caller. No independence approximation
of multiple interacting edited occurrences.
"""
from fractions import Fraction as F
from collections import defaultdict
import time
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M
import pretrain_native_shared_latent_20261231 as S
import pretrain_native_tree_inside_outside_20261231 as T

def count_graph(left,right,Q,G,*,max_states=None,max_scc=None):
    """Annotated weighted path law, joint child evidence and local output
    continuation factor. Nonterminal edge label is actual (s,column,y);
    EOS weights retained separately by same cell key.
    """
    start=time.perf_counter();o=Q.orientation
    A=left.orient(bool(o&1),None,max_states);B=right.orient(bool(o&2),None,max_states)
    pair=lambda a,b:N.AI[a]*N.N+N.AI[b]
    U=M.align_pair(A,B,bool(o&8),bool(o&16),pair,max_states)
    I,hd=U.normalize(max_scc);G=G.orient(bool(o&4)).trim();index=S.label_index(G)
    end=I.n;ids={};states=[];alpha=[];edges=[];term=[]
    def get(k):
        if k not in ids:
            if max_states is not None and len(states)>=max_states:raise C.ResourceLimit('count graph states')
            ids[k]=len(states);states.append(k);alpha.append(F(0))
        return ids[k]
    for i,a in enumerate(I.alpha):
        if a:
            for g,b in enumerate(G.alpha):
                if b:alpha[get((i,0,g))]+=a*b
    k=0
    while k<len(states):
        i,s,g=states[k];R=defaultdict(F);f=defaultdict(F)
        if i==end:arcs=[(N.PP,end,F(1))]
        else:
            arcs=list(I.edges[i])
            if I.final[i]:arcs.append((N.PP,end,I.final[i]))
        assert sum(w for u,j,w in arcs)==1
        for u,j,w in arcs:
            d,p=Q.cell(s,u)
            if G.final[g]:
                z=w*p[N.AI[N.EOS]]*G.final[g]
                if z:f[s,u,N.EOS]+=z
            for y,L in index[g].items():
                mass=w*p[N.AI[y]]
                if mass:
                    for h,v in L:
                        if v:R[(s,u,y),get((j,d,h))]+=mass*v
        edges.append(tuple((a,j,w) for (a,j),w in sorted(R.items()) if w));term.append(dict(f));k+=1
    # All generated nodes reachable; retain only positive-terminal ancestors.
    rev=[[] for _ in states];good={i for i,v in enumerate(term) if v};todo=list(good)
    for i,R in enumerate(edges):
        for a,j,w in R:rev[j].append(i)
    while todo:
        i=todo.pop()
        for j in rev[i]:
            if j not in good:good.add(j);todo.append(j)
    lst=sorted(good);idx={i:j for j,i in enumerate(lst)}
    terminal=tuple(term[i] for i in lst)
    W=C.WA(tuple(alpha[i] for i in lst),
           tuple(tuple((a,idx[j],w) for a,j,w in edges[i] if j in idx) for i in lst),
           tuple(sum(f.values(),F(0)) for f in terminal))
    return W,terminal,dict(alignment=I.stats(),alignment_completion=hd,output_potential=G.stats(),
        untrimmed_states=len(states),annotated=W.stats(),build_s=time.perf_counter()-start)

def local_counts(left,right,Q,output,*,max_states=None,max_scc=None):
    t=time.perf_counter();W,term,diag=count_graph(left,right,Q,output,max_states=max_states,max_scc=max_scc)
    h,hd=W.total_vector(max_scc);v,vd=W.visits(max_scc)
    Z=sum(a*b for a,b in zip(W.alpha,h));assert Z>0
    assert Z==sum(a*b for a,b in zip(v,W.final))
    counts=defaultdict(F)
    for i,R in enumerate(W.edges):
        for a,j,w in R:counts[a]+=v[i]*w*h[j]
        for a,w in term[i].items():counts[a]+=v[i]*w
    counts={a:x/Z for a,x in counts.items() if x}
    assert sum(x for (s,u,y),x in counts.items() if y==N.EOS)==1
    return counts,Z,dict(graph=diag,completion=hd,visits=vd,positive_events=len(counts),
        expected_steps=str(sum(counts.values(),F(0))),evidence=str(Z),wall_s=time.perf_counter()-t)

def cell_signature(Q):
    return Q.kind,Q.noise,Q.q,Q.cells

def tree_counts(tree,tie):
    """Group all explicit Branch uses by caller's tied-cell identity.
    Identical cell laws inside each group required; orientation may vary.
    """
    pools={};providers={};reports=[]
    for n in tree.nodes.values():
        if not isinstance(n,T.Branch):continue
        k=tie(n);Q=n.provider
        if k in providers:assert cell_signature(providers[k])==cell_signature(Q)
        else:providers[k]=Q;pools[k]=defaultdict(F)
        G=T.multiply_factors([tree.outside(n),tree.loc[id(n)]],max_states=tree.ms)
        c,z,d=local_counts(tree.ins[id(n.left)],tree.ins[id(n.right)],Q,G,
                            max_states=tree.ms,max_scc=tree.mc)
        assert z==tree.evidence
        for a,w in c.items():pools[k][a]+=w
        reports.append((id(n),k,d))
    return {k:dict(v) for k,v in pools.items()},providers,reports

def same_transitions(P,Q):
    if len(P.cells)!=len(Q.cells):return False
    return all(P.cell(s,u)[0]==Q.cell(s,u)[0] for s in range(len(P.cells)) for u in range(N.N*N.N))

def ratio_terms(tree,tie,pools,replacements):
    """Every actually replaced Branch must preserve alignment/orientation
    and state transition for emission-only Jensen certificate. Code price
    and evidence factors external and unchanged. For structural edits
    use exact replay, not this certificate.
    """
    by_key={}
    for n in tree.nodes.values():
        if not isinstance(n,T.Branch):continue
        k=tie(n)
        if k not in replacements:continue
        P,Q=n.provider,replacements[k]
        assert P.orientation==Q.orientation and same_transitions(P,Q)
        if k in by_key:assert cell_signature(by_key[k])==cell_signature(P)
        else:by_key[k]=P
    out=defaultdict(F)
    for k,P in by_key.items():
        Q=replacements[k]
        for (s,u,y),c in pools[k].items():
            va=P.cell(s,u)[1][N.AI[y]];vb=Q.cell(s,u)[1][N.AI[y]]
            assert va>0 and vb>0
            if va!=vb:out[vb/va]+=c
    return dict(out)

def rational_jensen_lower(terms):
    # log r >= 1-1/r, exp x>=1+x, all exact Fraction.
    return max(F(0),F(1)+sum(c*(1-1/r) for r,c in terms.items()))

def log2_interval(terms):
    # ln 2 = 2 atanh(1/3), positive exact remainder bound.
    z=F(1,3);s=F(0);v=z
    for j in range(terms):s+=2*v/(2*j+1);v*=z*z
    return s,s+2*v/((2*terms+1)*(1-z*z))

def positive_log_interval(r,terms,l2):
    # Range reduce to t in [1,2) to guarantee |atanh arg|<=1/3.
    assert r>0 and terms>0
    k=r.numerator.bit_length()-r.denominator.bit_length()
    scale=(F(2**k) if k>=0 else F(1,2**(-k)))
    x=r/scale
    if x<1:k-=1;x*=2
    elif x>=2:k+=1;x/=2
    assert 1<=x<2
    z=(x-1)/(x+1);s=F(0);v=z
    for j in range(terms):s+=2*v/(2*j+1);v*=z*z
    hi=s+2*v/((2*terms+1)*(1-z*z));a,b=l2
    return (s+k*a,hi+k*b) if k>=0 else (s+k*b,hi+k*a)

def jensen_log_certificate(terms,code_bits,*,term_cap):
    """Certify positive lower bound on true log likelihood gain minus
    actual code bit delta. Negative Jensen bound is NOT rejection proof.
    Exact rational series intervals, refine only while decision unresolved.
    term_cap is a declared evaluation resource parameter.
    """
    assert term_cap>=1;n=1;B=F(code_bits)
    while True:
        l2=log2_interval(n);a=b=F(0)
        for r,c in terms.items():
            l,h=positive_log_interval(r,n,l2);a+=c*l;b+=c*h
        a-=B*(l2[1] if B>=0 else l2[0]);b-=B*(l2[0] if B>=0 else l2[1])
        if a>0:return dict(certified_improvement=True,jensen_interval=(a,b),terms=n)
        if b<=0 or n>=term_cap:return dict(certified_improvement=False,jensen_interval=(a,b),terms=n)
        n=min(term_cap,n*2)

def tied_replay(tree,tie,replacements):
    """Exact all-occurrence edit: recompute only changed ancestor closure,
    reuse immutable inside series of unaffected subtrees. Replacements
    may alter transitions/representation; all fixed evidence factors and
    fixed Leaf priors must be parameter-independent.
    """
    t=time.perf_counter();changed=reused=0;reports=[]
    def visit(n):
        nonlocal changed,reused
        if isinstance(n,T.Leaf):reused+=1;return tree.ins[id(n)],False
        A,ac=visit(n.left);B,bc=visit(n.right);g=tie(n)
        if not ac and not bc and g not in replacements:
            reused+=1;return tree.ins[id(n)],False
        Q=replacements.get(g,n.provider);changed+=1
        V,_,d=M.compose_pair(A,B,Q,max_states=tree.ms,max_scc=tree.mc);P=M.Operand.compiled(V)
        if n.evidence:
            J,ed=S.posterior(P,[tree.loc[id(n)]],max_states=tree.ms,max_scc=tree.mc)
            P=J.joint;d=dict(prior=d,evidence=ed)
        reports.append((id(n),d));return P,True
    P,_=visit(tree.root);Z=P.W.trim().total(tree.mc)
    return Z,dict(ratio=str(Z/tree.evidence) if tree.evidence else None,recomputed_branches=changed,
                    reused_nodes=reused,branch_reports=reports,wall_s=time.perf_counter()-t)
