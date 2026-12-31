"""Exact packed acyclic stochastic native program forest.
A repeated template call is a FRESH independent draw; no shared alias.
Finite normalized categorical alternatives with fixed local context.
Outside messages scaled by exact prior expected occurrence count, so
pointwise likelihood bound remains <=1 despite repeated template uses.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
import time
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M
import pretrain_native_shared_latent_20261231 as S
import pretrain_native_tree_inside_outside_20261231 as T
import pretrain_native_tree_tied_training_20261231 as R

@dataclass(frozen=True)
class Alternative:
    weight:F
    prior:object=None
    provider:object=None
    left:object=None
    right:object=None
    evidence:tuple=()
    def __post_init__(self):
        assert isinstance(self.weight,(int,F)) and self.weight>=0
        if self.provider is None:
            assert isinstance(self.prior,M.Operand) and self.left is None and self.right is None
        else:
            assert self.prior is None and self.left is not None and self.right is not None

@dataclass(frozen=True)
class Template:
    alternatives:tuple
    evidence:tuple=()
    def __post_init__(self):
        assert self.alternatives and sum(a.weight for a in self.alternatives)==1

def weighted_union(rows,*,reverse=False,max_states=None):
    """Nonnegative weighted disjoint union of operands/potentials. No
    normalization or accidental path deduplication."""
    A=[];E=[];Z=[]
    for weight,source in rows:
        assert isinstance(weight,(int,F)) and weight>=0
        if not weight:continue
        W=source.W if source.reverse==reverse else source.W.reverse()
        W=W.trim();k=len(A)
        if max_states is not None and k+W.n>max_states:raise C.ResourceLimit('mixture states')
        A.extend(weight*a for a in W.alpha);Z.extend(W.final)
        E.extend(tuple((y,k+j,w) for y,j,w in R) for R in W.edges)
    return C.WA(tuple(A),tuple(E),tuple(Z))

class Forest:
    def __init__(self,root,*,max_states=None,max_scc=None):
        self.root=root;self.ms=max_states;self.mc=max_scc
        self.nodes={};self.order=[];active=set()
        def visit(v):
            k=id(v)
            if k in active:raise ValueError('cyclic template graph')
            if k in self.nodes:return
            if not isinstance(v,Template):raise TypeError('template')
            active.add(k);self.nodes[k]=v
            for a in v.alternatives:
                if a.provider is not None:visit(a.left);visit(a.right)
            active.remove(k);self.order.append(v)
        visit(root)
        self.local={};self.alt_local={};self.ins={};self.alt_prior={};self.inside_diag={}
        self.prior_occ={};self.external={};self.ctx={};self.outside_diag={}
        self.option=None;self.occ=None;self.cells=None;self.outside_complete=False
        for v in self.order:
            k=id(v);self.local[k]=T.multiply_factors(v.evidence,max_states=self.ms)
            for j,a in enumerate(v.alternatives):
                self.alt_local[k,j]=T.multiply_factors(a.evidence,max_states=self.ms)
            P,alts,d=self._inside(v,self.ins,tuple(a.weight for a in v.alternatives),{})
            self.ins[k]=P;self.alt_prior.update(alts);self.inside_diag[k]=d
        self.evidence=self.ins[id(root)].W.total(self.mc)

    def _inside(self,v,children,weights,repl):
        k=id(v);assert len(weights)==len(v.alternatives) and all(isinstance(w,(int,F)) and w>=0 for w in weights) and sum(weights)==1
        mix=[];priors={};report=[]
        for j,(a,w) in enumerate(zip(v.alternatives,weights)):
            if not w:continue
            if a.provider is None:P=a.prior;d={}
            else:
                Q=repl.get((k,j),a.provider)
                V,_,d=M.compose_pair(children[id(a.left)],children[id(a.right)],Q,max_states=self.ms,max_scc=self.mc)
                P=M.Operand.compiled(V)
            priors[k,j]=P
            if a.evidence:
                J,di=S.posterior(P,[self.alt_local[k,j]],max_states=self.ms,max_scc=self.mc)
                P=J.joint;d=dict(prior=d,evidence=di)
            mix.append((w,P));report.append((j,d))
        P=M.Operand(weighted_union(mix,max_states=self.ms),False)
        if v.evidence:
            J,di=S.posterior(P,[self.local[k]],max_states=self.ms,max_scc=self.mc)
            P=J.joint
        else:di=None
        return P,priors,dict(alternatives=report,node_evidence=di,inside=P.W.stats())

    def compute_outside(self):
        if self.outside_complete:return
        # An interrupted resource-capped build must never look complete.
        self.prior_occ={};self.external={};self.ctx={};self.outside_diag={}
        # Unobserved prior expected number of calls per template. It is
        # an upper bound on unnormalized outside likelihood pointwise.
        incoming=defaultdict(list);incoming[id(self.root)].append((F(1),T.event_potential()))
        for v in reversed(self.order):
            k=id(v);parts=incoming[k];m=sum((w for w,p in parts),F(0));self.prior_occ[k]=m
            if not m:continue
            o=S.Potential(weighted_union([(w/m,p) for w,p in parts],max_states=self.ms),False)
            self.external[k]=o;report=[]
            for j,a in enumerate(v.alternatives):
                if not a.weight:continue
                G=T.multiply_factors([o,self.local[k],self.alt_local[k,j]],max_states=self.ms)
                self.ctx[k,j]=G
                if a.provider is None:continue
                for slot,(child,sibling) in enumerate(((a.left,a.right),(a.right,a.left))):
                    V,d=T.backward(a.provider,self.ins[id(sibling)],G,slot,max_states=self.ms,max_scc=self.mc)
                    incoming[id(child)].append((m*a.weight,V));report.append((j,slot,d))
            self.outside_diag[k]=dict(prior_expected_calls=str(m),outside=o.W.stats(),messages=report)
        self.outside_complete=True

    def posterior_options(self):
        if self.option is not None:return self.option,self.occ
        self.compute_outside();assert self.evidence>0
        counts={};occ={}
        for v in self.order:
            k=id(v);m=self.prior_occ[k];cc=[]
            for j,a in enumerate(v.alternatives):
                if not (m and a.weight):cc.append(F(0));continue
                J,_=S.posterior(self.alt_prior[k,j],[self.ctx[k,j]],max_states=self.ms,max_scc=self.mc)
                cc.append(m*a.weight*J.evidence/self.evidence)
            counts[k]=tuple(cc);occ[k]=sum(cc,F(0))
        assert occ[id(self.root)]==1
        # Expanded-tree occurrence conservation, not one occurrence per
        # template. Same child in both slots contributes twice.
        expected=defaultdict(F);expected[id(self.root)]=F(1)
        for v in self.order:
            for a,c in zip(v.alternatives,counts[id(v)]):
                if a.provider is not None:expected[id(a.left)]+=c;expected[id(a.right)]+=c
        assert all(occ[k]==expected[k] for k in occ)
        self.option=counts;self.occ=occ
        return counts,occ

    def marginal(self,v):
        self.posterior_options();k=id(v)
        if not self.prior_occ[k]:return None,F(0)
        J,d=S.posterior(self.ins[k],[self.external[k]],max_states=self.ms,max_scc=self.mc)
        assert self.prior_occ[k]*J.evidence/self.evidence==self.occ[k]
        # J.conditional() describes posterior OCCURRENCE-size-biased
        # output, not probability of template being visited.
        return J,self.occ[k]

    def posterior_cells(self):
        if self.cells is not None:return self.cells
        counts,_=self.posterior_options();out={}
        for v in self.order:
            k=id(v)
            for j,a in enumerate(v.alternatives):
                c=counts[k][j]
                if a.provider is None or not c:continue
                d,z,info=R.local_counts(self.ins[id(a.left)],self.ins[id(a.right)],a.provider,self.ctx[k,j],
                    max_states=self.ms,max_scc=self.mc)
                assert c==self.prior_occ[k]*a.weight*z/self.evidence
                out[k,j]={key:c*w for key,w in d.items()}
                assert sum(w for (s,u,y),w in out[k,j].items() if y==N.EOS)==c
        self.cells=out;return out

    def tied_providers(self,tie,replacements):
        # Assign the same candidate to all operation alternatives of a
        # declared param group, even zero-prob current alternatives.
        return {(id(v),j):replacements[tie(v,j,a)]
                for v in self.order for j,a in enumerate(v.alternatives)
                if a.provider is not None and tie(v,j,a) in replacements}

    def joint_ratio_terms(self,weights,providers):
        # Emission-only + categorical choice perturbations with fixed
        # topology and observation factors, all expanded uses tied.
        assert all(k in self.nodes for k in weights)
        assert all(k in self.nodes and 0<=j<len(self.nodes[k].alternatives) and self.nodes[k].alternatives[j].provider is not None for k,j in providers)
        cc,_=self.posterior_options();terms=defaultdict(F)
        for v in self.order:
            k=id(v)
            if k in weights:
                new=weights[k];assert len(new)==len(v.alternatives) and all(isinstance(w,(int,F)) and w>=0 for w in new) and sum(new)==1
                for a,w,c in zip(v.alternatives,new,cc[k]):
                    if c:
                        assert a.weight>0 and w>0
                        if w!=a.weight:terms[w/a.weight]+=c
        if providers:
            cells=self.posterior_cells()
            for (k,j),Q in providers.items():
                a=self.nodes[k].alternatives[j];P=a.provider
                assert P is not None and P.orientation==Q.orientation and R.same_transitions(P,Q)
                for (s,u,y),c in cells.get((k,j),{}).items():
                    p=P.cell(s,u)[1][N.AI[y]];q=Q.cell(s,u)[1][N.AI[y]]
                    assert p>0 and q>0
                    if p!=q:terms[q/p]+=c
        return dict(terms)

    def replay(self,weights=None,providers=None):
        """Exact joint alternative-weight/provider edits on fixed DAG.
        Recompute union of changed ancestor templates; unaffected inside
        series reused; topology changes rebuild new DAG separately."""
        weights={} if weights is None else weights;providers={} if providers is None else providers
        assert all(k in self.nodes for k in weights)
        assert all(k in self.nodes and 0<=j<len(self.nodes[k].alternatives) and self.nodes[k].alternatives[j].provider is not None for k,j in providers)
        start=time.perf_counter();P={};changed={};rebuild=reuse=0
        for v in self.order:
            k=id(v);hit=k in weights or any((k,j) in providers for j in range(len(v.alternatives)))
            if not hit:
                hit=any(a.provider is not None and (changed[id(a.left)] or changed[id(a.right)])
                        for a in v.alternatives)
            if hit:
                P[k],_,d=self._inside(v,P,weights.get(k,tuple(a.weight for a in v.alternatives)),providers)
                rebuild+=1
            else:P[k]=self.ins[k];reuse+=1
            changed[k]=hit
        z=P[id(self.root)].W.trim().total(self.mc)
        return z,dict(recomputed_templates=rebuild,reused_templates=reuse,wall_s=time.perf_counter()-start)
