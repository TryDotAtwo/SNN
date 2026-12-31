"""Exact inference over persistent live object labels with ambiguous reads.
Proper address chooser independent of labels in declared read ABI; labels'
joint posterior couples under observations. No fit or corpus."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from math import prod

class Dense:
    def __init__(self,scope,table):
        self.scope=tuple(scope);self.table=dict(table)
    def val(self,a):return self.table.get(tuple(a),F(0))

class Read:
    """One hidden-address observation = sum of univariate terms, optional
    repeated factor power. Retain implicit form, don't store 2^arity table."""
    def __init__(self,scope,terms,power=1):
        self.scope=tuple(scope);self.terms=tuple(tuple(map(F,t)) for t in terms);self.power=power
    def val(self,a):return sum(self.terms[i][z] for i,z in enumerate(a))**self.power
    def signature(self):return self.scope,self.terms

def scope_plan(domains,factors,order=None):
    # Include identities for unary marginal derivative probes.
    scopes=[set(f.scope) for f in factors]+[{v} for v in domains]
    rem=set(domains);order=[];steps=[];work=0;peak=0
    while rem:
        cand=[]
        for i in rem:
            inc=[S for S in scopes if i in S];U=set().union(*inc);c=prod(domains[v] for v in U)
            cand.append((c,len(U),i,U,len(inc)))
        size,_,i,U,k=min(cand);rem.remove(i);order.append(i);peak=max(peak,size)
        # Forward product and reverse prefix/suffix plus projection; named proxy.
        work+=size*(k+1);steps.append((i,tuple(sorted(U)),size,k));scopes=[S for S in scopes if i not in S]+[U-{i}]
    return {'order':order,'steps':steps,'work_proxy':work,'peak_scope_cells':peak,
      'joint_cells':prod(domains.values()),'direct_work_proxy':prod(domains.values())*(len(factors)+len(domains)+1)}

def enumerate_belief(domains,factors,max_joint=None):
    V=tuple(sorted(domains));size=prod(domains.values())
    if max_joint is not None and size>max_joint:return {'status':'unresolved_cap'}
    pos={v:i for i,v in enumerate(V)};ix=[tuple(pos[v] for v in f.scope) for f in factors]
    marg={v:[F(0)]*domains[v] for v in V};Z=F(0);work=0
    for a in product(*(range(domains[v]) for v in V)):
        w=F(1)
        for f,p in zip(factors,ix):
            w*=f.val(tuple(a[j] for j in p));work+=1
            if not w:break
        if not w:continue
        Z+=w
        for i,v in enumerate(V):marg[v][a[i]]+=w
    return {'status':'exact' if Z else 'impossible','Z':Z,'marginal':{v:tuple(x/Z for x in row) for v,row in marg.items()} if Z else {},
       'method':'enumerate','factor_evaluations':work}

def eliminate_belief(domains,factors,plan,max_cells=None,max_work=None):
    """Exact forward variable elimination + zero-safe reverse adjoints.
    All unary marginal probes in one contraction. Named limits only."""
    if (max_cells is not None and plan['peak_scope_cells']>max_cells) or (max_work is not None and plan['work_proxy']>max_work):
        return {'status':'unresolved_cap','plan':plan}
    V=tuple(sorted(domains));N=len(factors);Flist=list(factors);probe={}
    for v in V:
        probe[v]=len(Flist);Flist.append(Dense((v,),{(i,):F(1) for i in range(domains[v])}))
    active=set(range(len(Flist)));tape=[];evals=0
    for v in plan['order']:
        inc=tuple(sorted(i for i in active if v in Flist[i].scope))
        U=tuple(sorted(set().union(*(set(Flist[i].scope) for i in inc))))
        W=tuple(x for x in U if x!=v);pos={x:i for i,x in enumerate(U)}
        idx=[tuple(pos[x] for x in Flist[i].scope) for i in inc];outix=tuple(pos[x] for x in W);T=defaultdict(F)
        for a in product(*(range(domains[x]) for x in U)):
            q=F(1)
            for i,p in zip(inc,idx):q*=Flist[i].val(tuple(a[j] for j in p));evals+=1
            T[tuple(a[j] for j in outix)]+=q
        j=len(Flist);Flist.append(Dense(W,T));active.difference_update(inc);active.add(j)
        tape.append((U,inc,idx,outix,j))
    # Remaining constants; use prefix/suffix products for zero-safe derivatives.
    rem=tuple(sorted(active));assert all(not Flist[i].scope for i in rem)
    A={};vals=[Flist[i].val(()) for i in rem];pref=[F(1)]
    for z in vals:pref.append(pref[-1]*z)
    Z=pref[-1];s=F(1)
    for j in range(len(rem)-1,-1,-1):
        A[rem[j]]={():pref[j]*s};s*=vals[j]
    if not Z:return {'status':'impossible','Z':Z,'plan':plan}
    reverse=0
    for U,inc,idx,outix,j in reversed(tape):
        up=A.pop(j,{})
        for i in inc:A.setdefault(i,defaultdict(F))
        for a in product(*(range(domains[x]) for x in U)):
            g=up.get(tuple(a[k] for k in outix),F(0))
            if not g:continue
            sub=[tuple(a[k] for k in p) for p in idx]
            p=[F(1)];z=[]
            for i,x in zip(inc,sub):
                q=Flist[i].val(x);z.append(q);p.append(p[-1]*q);reverse+=1
            s=F(1)
            for k in range(len(inc)-1,-1,-1):
                A[inc[k]][sub[k]]+=g*p[k]*s;s*=z[k]
    m={v:tuple(A[probe[v]].get((x,),F(0))/Z for x in range(domains[v])) for v in V}
    assert all(sum(row)==1 for row in m.values())
    return {'status':'exact','Z':Z,'marginal':m,'method':'elimination_adjoint','forward_factor_evaluations':evals,'reverse_factor_evaluations':reverse,'plan':plan}

class LiveFilter:
    def __init__(self):self.domains={};self.factors=[];self.next_id=0;self.live={};self.read_index={}
    def birth(self,o,prior,refs=()):
        """Independent prior tuple or conditional dense row dict indexed by
        already-live refs. Proper all input rows; old causal identities."""
        assert o not in self.live and len(set(refs))==len(refs)
        R=tuple(self.live[k] for k in refs)
        P={():tuple(map(F,prior))} if not isinstance(prior,dict) else {k:tuple(map(F,v)) for k,v in prior.items()}
        assert set(P)==set(product(*(range(self.domains[v]) for v in R)))
        r=len(next(iter(P.values())));assert r and all(len(row)==r and min(row)>=0 and sum(row)==1 for row in P.values())
        i=self.next_id;self.next_id+=1;self.live[o]=i;self.domains[i]=r
        self.factors.append(Dense(R+(i,),{a+(z,):p for a,row in P.items() for z,p in enumerate(row) if p}))
    def posterior(self,max_joint=None,max_cells=None,max_work=None):
        p=scope_plan(self.domains,self.factors)
        # Choose by named factor-operation proxy if both cap-feasible.
        direct_ok=max_joint is None or p['joint_cells']<=max_joint
        ve_ok=(max_cells is None or p['peak_scope_cells']<=max_cells) and (max_work is None or p['work_proxy']<=max_work)
        if direct_ok and (not ve_ok or p['direct_work_proxy']<=2*p['work_proxy']):return enumerate_belief(self.domains,self.factors,max_joint)
        if ve_ok:return eliminate_belief(self.domains,self.factors,p,max_cells,max_work)
        return {'status':'unresolved_cap','plan':p}
    def query_law(self,weights,rows,**caps):
        """Address chooser fixed given causal input; label-independent.
        Next law only singleton marginals, but update is joint factor."""
        rows={o:tuple(tuple(map(F,v)) for v in R) for o,R in rows.items()}
        ids=tuple(sorted(weights,key=lambda o:self.live[o]));assert ids and set(ids)==set(rows) and all(F(weights[o])>=0 for o in ids) and sum(map(F,weights.values()))==1
        r=len(rows[ids[0]][0]);assert all(len(rows[o])==self.domains[self.live[o]] and all(len(v)==r and min(v)>=0 and sum(v)==1 for v in rows[o]) for o in ids)
        b=self.posterior(**caps)
        if b['status']!='exact':return b
        q=tuple(sum(F(weights[o])*b['marginal'][self.live[o]][z]*F(rows[o][z][y]) for o in ids for z in range(len(rows[o]))) for y in range(r))
        assert sum(q)==1;return {'status':'exact','law':q,'belief':b}
    def observe(self,weights,rows,y,repeat=1):
        """Add proper hidden-address observation (unnormalized likelihood
        factor). No inference performed until requested. All factors charged."""
        ids=tuple(sorted(weights,key=lambda o:self.live[o]));assert ids and set(ids)==set(rows) and sum(map(F,weights.values()))==1 and all(F(weights[o])>=0 for o in ids) and isinstance(repeat,int) and repeat>=1
        r=len(rows[ids[0]][0]);assert 0<=y<r and all(len(rows[o])==self.domains[self.live[o]] and all(len(v)==r and min(v)>=0 and sum(v)==1 for v in rows[o]) for o in ids)
        f=Read(tuple(self.live[o] for o in ids),tuple(tuple(F(weights[o])*F(row[y]) for row in rows[o]) for o in ids),repeat)
        key=f.signature()
        if key in self.read_index:self.read_index[key].power+=repeat
        else:self.factors.append(f);self.read_index[key]=f
    def release(self,o,max_cells=None):
        v=self.live[o];inc=[f for f in self.factors if v in f.scope]
        U=tuple(sorted(set().union(*(set(f.scope) for f in inc))));size=prod(self.domains[x] for x in U)
        if max_cells is not None and size>max_cells:return {'status':'unresolved_cap','cells':size}
        W=tuple(x for x in U if x!=v);pos={x:i for i,x in enumerate(U)};ix=[tuple(pos[x] for x in f.scope) for f in inc];T=defaultdict(F)
        for a in product(*(range(self.domains[x]) for x in U)):
            q=prod(f.val(tuple(a[j] for j in p)) for f,p in zip(inc,ix));T[tuple(a[pos[x]] for x in W)]+=q
        self.factors=[f for f in self.factors if v not in f.scope]+[Dense(W,T)]
        del self.live[o];del self.domains[v];self.read_index={f.signature():f for f in self.factors if isinstance(f,Read)}
        return {'status':'exact','elimination_cells':size}

def graph_likelihood(n,edges,k):
    f=LiveFilter()
    for v in range(n):f.birth(v,(F(1,2),F(1,2)))
    rows=((F(1),F(0)),(F(0),F(1)))
    for u,v in edges:f.observe({u:F(1,2),v:F(1,2)},{u:rows,v:rows},1,k)
    return f.posterior()['Z']
