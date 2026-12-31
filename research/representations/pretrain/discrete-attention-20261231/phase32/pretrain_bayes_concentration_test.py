from bayes_conc import *
from bayes_reset import *
from itertools import product
from random import Random
import json

def stirling(n):
    R=[1]
    for j in range(n):
        S=[0]*(len(R)+1)
        for i,x in enumerate(R):S[i]+=j*x;S[i+1]+=x
        R=S
    return R
def brute_hierarchy(C,B,beta,a):
    K=len(B);z=F(0);M=[F(0)]*K
    cells=[(y,n,stirling(n))for r in C.values()for y,n in enumerate(r)if n]
    for m in product(*(range(len(p))for y,n,p in cells)):
        w=prod(p[j]*a**j for (y,n,p),j in zip(cells,m))
        if not w:continue
        T=[0]*K
        for (y,n,p),j in zip(cells,m):T[y]+=j
        s=sum(T);w*=prod(rising(beta*b,n)for b,n in zip(B,T))/rising(beta,s)
        z+=w
        for y in range(K):M[y]+=w*(beta*B[y]+T[y])/(beta+s)
    return z/prod(rising(a,sum(r))for r in C.values()),tuple(v/z for v in M)
def hierarchy_controls():
    R=Random(71);S=Counter()
    for rep in range(100):
        K=R.randrange(2,5);Q=R.randrange(1,4);N=R.randrange(0,9)
        C={q:[0]*K for q in range(Q)}
        for _ in range(N):C[R.randrange(Q)][R.randrange(K)]+=1
        b=[R.randrange(1,6)for y in range(K)];B=tuple(F(x,sum(b))for x in b);beta=F(R.randrange(1,6),R.randrange(1,4));H=Hierarchy(C,B,beta)
        for a in (F(1,3),F(1),F(3,2),F(5)):
            v,w=brute_hierarchy(C,B,beta,a)
            assert H.evidence(a)==v and H.mean(a)==w and H.score(a,7).fraction()==v*F(2)**-7
            S['brute_table_posteriors']+=1
            # True causal posterior predictive by evidence ratio at all states.
            for q in range(Q+1):
                z=H.predict(q,a)
                for y in range(K):
                    D={q:list(v)for q,v in C.items()};D.setdefault(q,[0]*K)[y]+=1
                    assert Hierarchy(D,B,beta).evidence(a)==v*z[y]
                    S['predictive_evidence_ratios']+=1
        assert H.evidence(None)==prod(rising(beta*b,n)for b,n in zip(B,H.global_counts))/rising(beta,N)
        assert H.mean(None)==tuple((beta*b+n)/(beta+N)for b,n in zip(B,H.global_counts))
        ok=all(sum(n>0 for n in r)<=1 for r in C.values())
        assert (H.evidence(0)>0)==ok
        if ok:
            T=[sum(bool(r[y])for r in C.values())for y in range(K)]
            assert H.mean(0)==tuple((beta*b+n)/(beta+sum(T))for b,n in zip(B,T))
        S['endpoints']+=1
    # Pooled raw counts insufficient: two repeat observations in one state
    # vs same outcome across two states, true θ0 posterior means differ.
    B=(F(1,2),F(1,2));A=Hierarchy({0:(2,0)},B,2);C=Hierarchy({0:(1,0),1:(1,0)},B,2)
    assert A.mean(1)==(F(7,10),F(3,10))and C.mean(1)==(F(3,4),F(1,4))
    assert A.evidence(1)==F(5,12) and C.evidence(1)==F(1,3)
    # All observed state-symbol counts are 1: compulsory table shifts
    # collapse the root polynomial to one coefficient, even at 200 tokens.
    D={q:(1,0)if q%2 else(0,1)for q in range(200)};K=Hierarchy(D,B,2)
    assert K.residual_degree==0 and len(K.H)==1 and K.min_degree==200
    for a in (0,F(1,3),1,F(777),None):
        assert K.evidence(a)==K.evidence(None) and K.mean(a)==K.mean(None)
    return dict(S,pooled_not_sufficient=True,mandatory_shift_200_to_degree0=True)
def flat_controls():
    R=Random(81);S=Counter();K=3;B={0:tuple(F(x,6)for x in (1,2,3)),1:(F(1,2),F(1,4),F(1,4))}
    grid=alpha_grid(16,F(3,2))
    for _ in range(70):
        q=0;C={0:[0]*K,1:[0]*K};X=[]
        for t in range(R.randrange(2,17)):
            y=R.randrange(K);X.append((q,y));C[q][y]+=1;q=y%2
        A=FlatBank(C,B)
        for key,a in grid:
            P0=F(1);Z={0:[0]*K,1:[0]*K};rows=[]
            for q,y in X:
                p=predictive(Z[q],B[q],a)[y];P0*=p;rows.append((B[q][y],Z[q][y],sum(Z[q]),1));Z[q][y]+=1
            assert flat_evidence(C,B,a)==P0==A.score(a).fraction()==CausalBank(rows).score(a).fraction()
            S['flat_histo_vs_path_cells']+=1
        prices=lambda key,a:0 if a is None else 8+key%3
        x,y,n=select(A,grid,prices)
        assert x.fraction()==max(flat_evidence(C,B,a)*F(2)**(-prices(key,a))for key,a in grid)
        S['finite_priced_alpha_optima']+=1
    # True flat likelihood is not globally concave in normalized tickets:
    # counts2,2, B=.5: L(λ)=λ(2−λ)/(16(3−2λ)), log second at1 =2>0.
    C={0:(2,2)};B={0:(F(1,2),F(1,2))}
    def L(x):return x*(2-x)/(16*(3-2*x))
    for k,a in alpha_grid(256):
        assert flat_evidence(C,B,a)==L(F(k,256))
    assert L(F(1)) * L(F(126,128))>L(F(127,128))**2
    # Dynamic pooled B is a proper different law; after repeat two, hierarchy differs.
    return dict(S,nonconcave_true_ticket=True)
def mixture_controls():
    A=(F(0),F(1,2),F(5),None);w0=prefix_prior((3,3,3,2),3)
    C={0:[0,0],1:[0,0]};B={0:(F(1,3),F(2,3)),1:(F(2,3),F(1,3))}
    seq=[(0,0),(1,1),(0,1),(0,0),(1,0),(1,0),(0,0)]
    w=w0;paths=[F(1)]*len(A);Z=F(1);S=Counter()
    for q,y in seq:
        p,a=effective_concentration(C[q],B[q],A,w)
        direct=tuple(sum(v*predictive(C[q],B[q],alpha)[j]for alpha,v in zip(A,w))for j in range(2))
        assert p==direct
        z,w=parameter_update(C[q],B[q],y,A,w);assert z==p[y];Z*=z
        for j,alpha in enumerate(A):paths[j]*=predictive(C[q],B[q],alpha)[y]
        C[q][y]+=1
        S['posterior_mixture_reads']+=1
        assert Z==sum(v*x for v,x in zip(w0,paths))
        assert all(Z>=v*x for v,x in zip(w0,paths))
    z=[effective_concentration((n,0),B[0],A,w0)[1]for n in range(1,100)]
    assert all(a<=b for a,b in zip(z,z[1:]))
    return dict(S,monotone_in_N_fixed_posterior=True)

def literal_reset(X,B,a,h,G):
    if not X:return F(1)
    Z=F(0);n=len(X)
    for r in product((0,1),repeat=n-1):
        s=0;w=prob(B[X[0][0]])[X[0][1]]
        for t,reset in enumerate(r,1):
            q,y=X[t];g=h*G[t][s]
            if reset:s=t;w*=g*prob(B[q])[y]
            else:
                C=[sum(q0==q and y0==j for q0,y0 in X[s:t])for j in range(len(B[q]))]
                w*=(1-g)*predictive(C,B[q],a)[y]
        Z+=w
    return Z
def reset_controls():
    R=Random(133);S=Counter();B={0:(F(1,2),F(1,2)),1:(F(1,4),F(3,4))}
    for _ in range(65):
        X=tuple((R.randrange(2),R.randrange(2))for t in range(R.randrange(0,9)))
        a=R.choice([F(0),F(1,3),F(1),F(5),None])
        G=tuple(tuple(F(R.randrange(5),4)for s in range(t))for t in range(len(X)))
        H=[F(j,7)for j in range(8)]
        L,_=fit_hazards(X,B,a,H,False,G,force='poly');M,_=fit_hazards(X,B,a,H,False,G,force='scalar')
        for h,z,v in zip(H,L,M):
            assert z==v==literal_reset(X,B,a,h,G);S['all_hazard_path_cells']+=1
        # Proper next distribution equals likelihood ratios for every legal y.
        h=F(1,2);W=filter_state(X,B,a,h,G)
        if X and not sum(W):continue
        for q in B:
            nextG=tuple(F(R.randrange(5),4)for _ in X);p=reset_predict(X,B,a,h,q,W,nextG)
            assert sum(p)==1
            for y in range(len(p)):
                Y=X+((q,y),);v=literal_reset(Y,B,a,h,G+(nextG,))
                old=sum(W)if X else F(1)
                assert v==old*p[y];S['reset_predictive_ratios']+=1
        # Local independent resets on visits: full path product equals per-q
        # literal reset enumerations. Distinct from global all-state reset.
        Z,_=fit_hazards(X,B,a,H,True,force='poly')
        for h,z in zip(H,Z):
            y=F(1)
            for q in B:
                v=tuple(r for r in X if r[0]==q)
                g=[tuple(F(1)for _ in range(t))for t in range(len(v))]
                y*=literal_reset(v,B,a,h,g)
            assert y==z;S['state_local_path_cells']+=1
    # Exact joint α/h/mode finite priced selection, no arbitrary scalarized RAM.
    X=((0,0),(0,0),(1,1),(0,1),(1,0),(0,1))
    A=alpha_grid(6);H=[(i,F(i,5))for i in range(6)]
    def code(mode,key,a,hkey,h):return 0 if a is None else (3+key%2)+(1 if mode else 2)+(4 if h else 0)
    w,ans,L=joint_select(X,B,A,H,code)
    z=max(fit_hazards(X,B,a,[h],mode)[0][0]*F(2)**(-code(mode,k,a,j,h))
          for mode in (False,True)for k,a in A for j,h in H)
    assert w.fraction()==z
    return dict(S,joint_priced_optimum=True)
def modes_control():
    B={0:(F(1,2),F(1,2)),1:(F(1,3),F(2,3))};B0=(F(2,3),F(1,3))
    X=((0,0),(0,0),(0,1),(0,0),(1,0),(1,1),(0,1),(1,0))
    A=alpha_grid(4);H=[(i,F(i,4))for i in range(5)];V=(F(1),F(3))
    C={q:[sum(q==r and j==y for r,y in X)for j in range(2)]for q in B}
    # Manufactured legal code lengths and feasibility, not a deployed codec.
    CODES={'flat':0,'hierarchy':2,'global_reset':1,'local_reset':1}
    def bits(m,p):return CODES[m]+(0 if m=='flat' and p[1] is None else 2)
    def allow(m,p):return not(m=='local_reset'and not p[-1])
    T=[]
    for k,a in A:T.append(('flat',(k,a),flat_evidence(C,B,a)))
    for b in V:
        M=Hierarchy(C,B0,b)
        for k,a in A:T.append(('hierarchy',(b,k,a),M.evidence(a)))
    for loc in (False,True):
        for k,a in A:
            for hk,h in H:T.append(('local_reset'if loc else'global_reset',(k,a,hk,h),fit_hazards(X,B,a,[h],loc)[0][0]))
    M=[(v*F(2)**-bits(m,p),m,p)for m,p,v in T if allow(m,p)]
    z,w,L=choose_modes(X,B,A,(B0,V,A),
                      [(False,A,H,None),(True,A,H,None)],bits,allow)
    assert z.fraction()==max(c for c,m,p in M)
    assert any((w[0],w[1])==(m,p) and z.fraction()==v for v,m,p in M)
    return {'feasible_costed_candidates':len(M),'joint_choice_exact':True}
def run():return dict(hierarchy=hierarchy_controls(),flat=flat_controls(),parameter=mixture_controls(),reset=reset_controls(),mode=modes_control())
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
