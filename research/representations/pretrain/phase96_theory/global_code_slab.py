"""Exact domain growth transaction. Retain old certified law only on
its immutable old slab; new option support must supply its own exact
causal factor stream or remain deferred. No old model replay."""
from dataclasses import dataclass
from math import prod
from fractions import Fraction as F
from hashlib import sha256
from time import perf_counter
from latent_capture_factor import uv,cap,Refused
from latent_independence_compare import Compare
from global_row_code import Book
from global_code_solver import solve,lower,choose
from parameter_map_ve import Score
def slabs(old,new):
    if len(old)!=len(new)or any(type(a)!=int or type(b)!=int or not 1<=a<=b for a,b in zip(old,new)):raise ValueError("nested finite row domains")
    O=tuple(tuple(range(n))for n in old);V=[O]
    for g,(a,b)in enumerate(zip(old,new)):
        if a==b:continue
        V.append(tuple(O[j]if j<g else tuple(range(a,b))if j==g else tuple(range(new[j]))for j in range(len(old))))
    if sum(prod(map(len,v))for v in V)!=prod(new):raise RuntimeError("slab partition volume")
    return tuple(V)
def subset(B,D):return Book(B.prefix,tuple(tuple(B.choices[g][j]for j in v)for g,v in enumerate(D)))
def source_identity(A,events):
    from collections import Counter
    R=Counter()
    for i,n in events:
        if type(i)!=int or not 0<=i<len(A.N)or type(n)!=int or n<1:raise ValueError("exact event factor")
        R[i]+=n
    b,at,n=A.arena_wire(tuple(R));w=b+uv(len(R))+b''.join(uv(at[i])+uv(k)for i,k in sorted(R.items()))
    return sha256(w).hexdigest()
@dataclass(frozen=True)
class Receipt:
    contract:str   # caller-declared identical observation/scoring contract
    source:str     # exact local factor function identity on THIS slab
    book:str       # complete row alternatives/static structure
    budget:object
    result:dict   # trusted certified prior outcome or unresolved witness
def certify(A,events,B,budget=None,*,contract,**kw):
    if type(contract)!=str or not contract:raise ValueError('same observed source contract')
    E=tuple(events);R=solve(A,E,B,budget,**kw)
    return Receipt(contract,source_identity(A,E),B.identity(),budget,R)
def validate_receipt(R,B,budget):
    if not isinstance(R,Receipt)or R.book!=B.identity()or R.budget!=budget or R.result['book']!=R.book or R.result['budget']!=budget:raise ValueError("old code/budget contract changed")
    w=R.result['best']
    if w is not None and (B.wire(w['assignment'])!=w['wire'] or len(w['wire'])!=w['fee_bytes']or budget is not None and w['fee_bytes']>budget):raise ValueError("receipt actual wire")
def global_witness(v,box):
    if v is None:return None
    return dict(v,assignment=tuple(box[g][j]for g,j in enumerate(v['assignment'])))
def transaction(old_B,old_receipt,expanded_B,provider,budget=None,*,compare=None,solve_kw=None,prune=True):
    """Exact new-domain box partition, old receipt only on old box.
    Provider(box)->(fresh Arena, exact local event factor stream),
    possibly reusing an actual union-support circuit; no inference
    from old care-filled q values. If missing, raise Refused.
    """
    cap(budget);C=Compare()if compare is None else compare;t=perf_counter();kw={}if solve_kw is None else dict(solve_kw)
    if old_B.prefix!=expanded_B.prefix or any(tuple(b[:len(a)])!=a for a,b in zip(old_B.choices,expanded_B.choices))or old_B.n!=expanded_B.n:raise ValueError("old physical choices/code changed")
    validate_receipt(old_receipt,old_B,budget);boxes=slabs(old_B.domains,expanded_B.domains);best=global_witness(old_receipt.result['best'],boxes[0]);known=old_receipt.result['certified'];rows=[dict(box=boxes[0],volume=prod(old_B.domains),source=old_receipt.source,reused=True,certified=known,book=old_receipt.book)];called=0;pruned=0;reason=None
    for box in boxes[1:]:
        B=subset(expanded_B,box);L=lower(B);meta=dict(box=box,volume=prod(map(len,box)),book=B.identity(),code_lower=L,reused=False)
        try:
            if budget is not None and L>budget:meta.update(certified=True,reason='actual code lower exceeds budget');rows.append(meta);pruned+=1;continue
            if prune and best is not None and best['positive']:
                U=Score((),L,());V=Score(best['powers'],best['fee_bytes'],())
                if C.compare(U.objective(),V.objective())<0:meta.update(certified=True,reason='unit likelihood / actual code upper below incumbent');rows.append(meta);pruned+=1;continue
            # Fresh slab source can be unavailable; no old event replay.
            called+=1;A,E,contract=provider(box);E=tuple(E)
            if contract!=old_receipt.contract:raise ValueError('different observed source contract')
            if A.D!=B.domains:raise ValueError("fresh slab domain mapping")
            R=certify(A,E,B,budget,contract=contract,**kw);validate_receipt(R,B,budget)
            z=global_witness(R.result['best'],box)
            if z is not None and expanded_B.wire(z['assignment'])!=z['wire']:raise RuntimeError("slab canonical code independent of omitted options")
            best=choose(z,best,C);known=known and R.result['certified'];meta.update(certified=R.result['certified'],source=R.source,result=R.result)
        except Refused as e:known=False;meta.update(certified=False,reason=str(e))
        rows.append(meta)
    return dict(certified=known,feasible=True if best is not None else False if known else None,best=best,boxes=tuple(rows),old_reused_once=True,new_provider_calls=called,
        proved_pruned_slabs=pruned,full_volume=prod(expanded_B.domains),comparison=C.report(),seconds=perf_counter()-t)

def narrow_budget(R,B,budget):
    """Exact receipt reuse under a smaller feasible set when the
    certified old optimum still fits. No source/parameter replay."""
    cap(budget);validate_receipt(R,B,R.budget)
    if not R.result['certified'] or budget is None and R.budget is not None or budget is not None and R.budget is not None and budget>R.budget:raise ValueError("not a certified narrower budget")
    w=R.result['best']
    if w is not None and budget is not None and w['fee_bytes']>budget:raise ValueError("old optimum no longer feasible; reoptimize old factors")
    q=dict(R.result,budget=budget,narrowed_from_budget=R.budget,reused_budget_proof=True)
    return Receipt(R.contract,R.source,R.book,budget,q)
