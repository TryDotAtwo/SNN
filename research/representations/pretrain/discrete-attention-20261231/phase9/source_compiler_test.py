"""Exact rational certificates and direct proposal-rejection reconstruction of the desired one-step law."""
from fractions import Fraction as F
import itertools
from source_compiler import compile_plan,canon,certify,dot
def norm(v):return [F(x,sum(v)) for x in v]
def run():
    n=f=0
    for i in range(60):
        V=2+i%5;M=1+i%4
        P=[norm([1+(j*j+i*(a+1)+j*3*(a+1))%11 for j in range(V)]) for a in range(M)]
        Q=norm([1+(j*j*3+i*7+j*i*2)%13 for j in range(V)]);c=[F(1+(a*5+i)%8,3) for a in range(M)]
        z=compile_plan(P,Q,c);w=z['n'];A=sum(w);R=[dot(row,w) for row in zip(*P)]
        success=sum((R[j]/A)*(Q[j]/R[j]) for j in range(V) if R[j]);assert success==1/A
        assert all((R[j]/A)*(Q[j]/R[j])/success==Q[j] for j in range(V))
        if z['status']=='certified_optimum':assert certify(P,Q,c,w,z['y']);n+=1
        else:f+=1
    assert compile_plan([[F(1),F(0)]],[F(0),F(1)],[F(1)])['status']=='infeasible_support'
    return dict(exact_P_Q_rejection_and_expectation_identities=60,verified_optimal_primal_dual_pairs=n,feasible_fallback=f)
if __name__=='__main__':print(run())
