"""Exact source deterministic-separator projection for arbitrary
positive finite factor programs. An actual neutral role carrier whose
directed observed posterior is exactly one-hot is deterministic under
EVERY learned emitted factor on same channel (zero support cannot
resurrect). Substitute it before variable elimination, split residual
factor/reward graph. No source data/runtime; actual caller certified
fixed values, factor identities and complete provenance.
"""
from array import array
from itertools import product
from persistent_cold_reward import extent,ix
from predictive_state_operations import Refused

def restrict(table,domains,fixed,cap,W=None):
    """Actual immutable dense local table, mixed-radix sorted scope.
    Extract only entries consistent with proven fixed values. No
    numeric approximation or new factor valuation. Result exact."""
    from reusable_factor_graph import Table
    S=tuple(table.scope)
    if any(j not in domains for j in S)or len(table.cells)!=extent(tuple(domains[j]for j in S),cap):raise ValueError('actual complete local factor table')
    if not any(j in fixed for j in S):return table
    A=tuple(j for j in S if j not in fixed);D=tuple(domains[j]for j in S);E=tuple(domains[j]for j in A)
    for j in S:
        if j in fixed and (type(fixed[j])is not int or not 0<=fixed[j]<domains[j]):raise ValueError('actual forced carrier value')
    n=extent(E,cap);I={j:i for i,j in enumerate(A)};B=array('Q')
    if W is not None:W.charge(n*max(1,len(S)),n,'actual deterministic factor projection')
    for x in product(*(range(d)for d in E)):
        z=tuple(fixed[j]if j in fixed else x[I[j]]for j in S)
        B.append(table.cells[ix(z,D)])
    if len(B)!=n:raise ArithmeticError('actual projected factor extent')
    return Table(A,B)

def neutral_point(pi,U):
    """Actual directed neutral source posterior pi_z*w_z. Simplex
    identity exact by proper channel. Return forced point if whole
    actual admissible box implies it, else None."""
    from fractions import Fraction as F
    pi=tuple(map(F,pi));U=tuple((F(a),F(b))for a,b in U)
    if len(pi)!=len(U)or min(pi)<=0 or sum(pi)!=1 or any(not 0<=a<=b<=1/p for p,(a,b)in zip(pi,U)):raise ValueError('actual neutral channel boxes')
    A=tuple((p*a,p*b)for p,(a,b)in zip(pi,U))
    if not sum(a for a,b in A)<=1<=sum(b for a,b in A):raise ValueError('actual normalized posterior enclosure')
    for i,(a,b)in enumerate(A):
        if a==1 or all(h==0 for j,(l,h)in enumerate(A)if j!=i):return i
    return None
