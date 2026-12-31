"""Actual GSM8K TRAIN evaluator diagnostic, no refit or test.
Consumes root's frozen GRA1 parser/prep exactly; uses own exact chart/arena.
"""
import time,hashlib,json,resource
from fractions import Fraction as F
from collections import defaultdict
import gsm_compose as Root
import pretrain_shared_operator_chart_20261231 as C
import pretrain_causal_atom_composition_20261231 as Atom

def native_ops():
    t={
      0:((F(1),(1,0)),(F(1),(0,1))),
      1:((F(1),(1,0)),(F(-1),(0,1))),
      2:((F(-1),(1,0)),(F(1),(0,1))),
      3:((F(1),(1,1)),),
      8:((F(1),(1,0)),),
      9:((F(1),(0,1)),)}
    return {i:C.Operator(lambda xs,i=i:Root.apply(Root.OPS[i],*xs),t.get(i)) for i in range(len(Root.OPS))}

def load():
    D=Root.docload('gsm8k_train.jsonl');R,_,T=Root.extract(D)
    W=open('gsm_joint.bin','rb').read();assert hashlib.sha256(W).hexdigest()=='3d394007e7eb936612f29f12d1a24373f6523c152aba11d97b905ee4ec322b4f'
    _,rules=Root.unpackgrammar(W);h=hashlib.sha256()
    for d in D:h.update(len(d).to_bytes(8,'little'));h.update(d)
    assert h.hexdigest()=='91c5e4b2dda48e4a3c7ef451d8c98f7a0b4a58a1f8baceaa2a69d4a38cbfa920'
    # prep source/event extraction independent of L; L is ONLY diagnostic
    # float score. Use zero placeholder to avoid repeating full base log scan.
    # All reported scores below compute actual exact q directly.
    class Zero:
        def __getitem__(self,k):return 0.
    fixed,changed=Root.prep(D,R,T,rules,[Zero()]*len(D))
    return D,fixed,changed

def rank_diagnostic(changed,ops):
    allrows=[];global_arena=C.SemanticArena(ops)
    for group,rec in changed.items():
        ids=sorted(set(i for row in rec for i in row[-1]))
        cfg=[];direct=[]
        for rank in Root.ranks_all(ids):
            for right in (False,True):
                cfg.append(C.Config({i:i for i in ids},dict(rank),{i:('R' if right else 'L') for i in ids}))
                direct.append((rank,right))
        U=sorted(set((r[-2],r[-1]) for r in rec));N=len(U)
        td=tr=tc=ts=ta=0.;calls=restricted=cells=prod=forest_groups=syntax=arena_prod=0
        pol=C.InfixPolicy()
        start_nodes=len(global_arena.nodes);start_sem=global_arena.semantic_computed
        for x,ids0 in U:
            # Strong direct fold comparator: actual root memo per expression,
            # each full candidate, plus independent local restriction dedup.
            t=time.perf_counter();truth=[Root.fold(x,ids0,r,a) for r,a in direct];td+=time.perf_counter()-t;calls+=len(truth)
            E=C.Expr(x,ids0)
            t=time.perf_counter();G=defaultdict(list)
            for j,c in enumerate(cfg):G[pol.key(E,0,len(x),c)].append(j)
            tmp={}
            for key,ii in G.items():tmp[key]=Root.fold(x,ids0,*direct[ii[0]])
            tr+=time.perf_counter()-t;restricted+=len(G)
            for key,ii in G.items():assert all(truth[j]==tmp[key] for j in ii)
            # Same local groups, exact subcell reuse.
            t=time.perf_counter();chart=C.Chart(E,ops);vals=[]
            for ii in G.values():
                d,m=chart.values(cfg[ii[0]]);assert len(d)==1 and sum(d.values())==1
                vv=next(iter(d))[1];assert all(vv==truth[j] for j in ii);cells+=m['cells_computed'];prod+=m['tuple_products']
            tc+=time.perf_counter()-t
            # Intern actual execution forests across all expressions/groups.
            t=time.perf_counter();builder=C.SyntaxBuilder(E,global_arena);Forset=defaultdict(list)
            for ii in G.values():Forset[builder.root(cfg[ii[0]])].extend(ii)
            ts+=time.perf_counter()-t;forest_groups+=len(Forset);syntax+=builder.computed
            t=time.perf_counter()
            for root,ii in Forset.items():
                d,m=global_arena.values(root);assert len(d)==1 and sum(d.values())==1
                vv=next(iter(d))[1];assert all(vv==truth[j] for j in ii);arena_prod+=m['tuple_products']
            ta+=time.perf_counter()-t
        allrows.append(dict(boundary_hex=group[0].hex(),suffix_hex=group[1].hex(),events=len(rec),unique_exprs=N,
            configs=len(cfg),direct_calls=calls,restricted_direct_calls=restricted,direct_s=td,restricted_s=tr,
            chart_s=tc,chart_cells=cells,chart_tuple_products=prod,arena_syntax_s=ts,arena_semantic_s=ta,
            arena_distinct_root_groups=forest_groups,arena_new_syntax_nodes=len(global_arena.nodes)-start_nodes,
            arena_new_semantic_nodes=global_arena.semantic_computed-start_sem,arena_tuple_products=arena_prod,
            all_exact_equal=True))
    return allrows

def base_byte(B,order,d,p):
    y=d[p];n,z,c=B[(0,0)];u=F(2*c.get(y,0)+1,2*n+256)
    for m in range(1,min(order,p)+1):
        r=B.get((m,int.from_bytes(d[p-m:p],'big')))
        if r:
            n,z,c=r;u=(c.get(y,0)+z*u)/(n+z)
    return u

def proper_law_diagnostic(D,fixed,changed,ops):
    B,order=Root.unpackbase(open('gsm_base.bin','rb').read());arena=C.SemanticArena(ops)
    old=[];new=[];t=time.perf_counter();all_distinct=0;valid=0;maxwidth=0;maxh=0;all_tree=0
    # Event metadata only. Exact q evaluated after temporal selection.
    for di,p,e,rank,ok,lp,g in fixed:
        row=(di,p,e,rank,('det',bool(ok),F(g)))
        old.append(row);new.append(row)
    for (bo,suf),rec in changed.items():
        ids=sorted(set(i for row in rec for i in row[-1]));cfg=C.Config({i:i for i in ids},{i:0 for i in ids},{i:'A' for i in ids})
        cache={}
        for di,p,rank,g,prior,x,ids0 in rec:
            if prior is not None:
                e=min(p+len(prior),len(D[di]));old.append((di,p,e,rank,('det',D[di][p:e]==prior[:e-p],F(g))))
            k=(x,ids0)
            if k not in cache:
                E=C.Expr(x,ids0);root=C.SyntaxBuilder(E,arena).root(cfg);d,m=arena.values(root)
                assert m['complete'];cache[k]=d;all_distinct+=1;maxwidth=max(maxwidth,len(d));all_tree+=int(sum(d.values())>1)
            d=cache[k]
            def render(v):
                if v[0]!='rat':return None
                z=Root.render(v[1]);return None if z is None else z+suf
            law=Atom.law_from_values(d,render,F(g))
            if not law.atoms:continue # actual no valid render => abstain; no occupancy
            H=Atom.common_horizon([law]);e=min(p+H,len(D[di]));valid+=1;maxh=max(maxh,H)
            new.append((di,p,e,rank,('law',law,H)))
    source_s=time.perf_counter()-t
    def choose(E):
        chosen=[];di0=-1;end=-1
        for r in sorted(E,key=lambda x:x[:4]):
            di,p,e,rank,_=r
            if di!=di0:di0=di;end=-1
            if p<end:continue
            end=e;chosen.append(r)
        return chosen
    A=choose(old);C1=choose(new);a=set(A);b=set(C1)
    # Deterministic exact source events shared by both trajectories cancel.
    old_only=a-b;new_only=b-a
    # All selected events must be unique to use sets safely.
    assert len(a)==len(A) and len(b)==len(C1)
    qcache={}
    def qrange(di,p,e):
        key=(di,p,e)
        if key not in qcache:qcache[key]=[base_byte(B,order,D[di],j) for j in range(p,e)]
        return qcache[key]
    def factor(row):
        di,p,e,rank,info=row;q=qrange(di,p,e)
        if info[0]=='det':
            _,ok,g=info
            return 1-g+g/Atom.Range(q)(0,len(q)) if ok else 1-g
        _,law,H=info
        return Atom.block_mass(D[di][p:e],q,law,H,relative=True)
    t=time.perf_counter()
    n=C.balanced_product(factor(r) for r in new_only);d=C.balanced_product(factor(r) for r in old_only);z=n/d
    score_s=time.perf_counter()-t
    import math
    return dict(model='all binary trees uniform, h=max valid rendered support, same frozen gates; fixed causal blocks, no fit',
                old_active=len(A),ambiguous_active=len(C1),exact_common_events_cancelled=len(a&b),
                old_changed_events=len(old_only),new_changed_events=len(new_only),composition_distinct_exprs=all_distinct,
                ambiguous_parse_exprs=all_tree,composition_valid_source_events=valid,max_semantic_support=maxwidth,max_horizon=maxh,
                exact_ratio_gt1=z>1,exact_ratio_eq1=z==1,delta_nat=math.log(z.numerator)-math.log(z.denominator),
                ratio_bits=[z.numerator.bit_length(),z.denominator.bit_length()],source_s=source_s,score_s=score_s,
                exact_base_ranges=len(qcache),arena_nodes=len(arena.nodes),arena_tuple_products=arena.work)
def main():
    t=time.perf_counter();D,fixed,changed=load();prep=time.perf_counter()-t;ops=native_ops()
    ranks=rank_diagnostic(changed,ops)
    print(json.dumps({'prep_s':prep,'ranks':ranks,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
    law=proper_law_diagnostic(D,fixed,changed,ops)
    print(json.dumps({'law':law,'wall_s':time.perf_counter()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
