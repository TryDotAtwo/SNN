"""Exact small checks and linear-time birth gradient for a binary latent writer on a renewal DAG."""
from fractions import Fraction as F
def score(E,theta,m0=F(0)):
    """E lists (end,matched coefficient c, centered signed read t, signed retention u, write feature z and v).
    Give a censored terminal edge u=v=0: mass correct and no future credit from terminal.
    Caller verifies normalization across all generative options, not merely matched edges.
    """
    n=len(E);A=[F(0)]*n;M=A.copy();A[0]=1;M[0]=m0
    for i,T in enumerate(E):
        for k,c,t,u,z,v in T:
            assert k>i and abs(u)+abs(v)<=1 and abs(theta*t)<=1 and c>=0
            a=A[i]+theta*t*M[i];m=M[i]+theta*t*A[i]
            A[k]+=c*a;M[k]+=c*(u*m+v*a)
    return A[-1]
def null_credit(E,m0=F(0)):
    """Returns d logZ/dtheta at 0 and its coefficients in m0/v_z for FIXED u_e, prior c_e and t_e.
    If distinct rows sharing a feature currently have different v, value is still correct but returned
    coefficient is of a tied shared addition. B positive on quantified doc. Costs O(edges+features) arithmetic.
    """
    n=len(E);A=[F(0)]*n;B=A.copy();W=A.copy();A[0]=B[-1]=1
    for i,T in enumerate(E):
        for k,c,t,u,z,v in T:A[k]+=c*A[i]
    for i in range(n-2,-1,-1):
        for k,c,t,u,z,v in E[i]:B[i]+=c*B[k];W[i]+=c*(t*B[k]+u*W[k])
    Z=B[0];assert Z==A[-1] and Z>0;G={};vsum=m0*W[0]
    for i,T in enumerate(E):
        for k,c,t,u,z,v in T:
            g=A[i]*c*W[k];G[z]=G.get(z,F(0))+g/Z;vsum+=v*g
    return vsum/Z,W[0]/Z,G
def rank(X):
    A=[list(map(F,x))for x in X];n=len(A);m=len(A[0]);r=0
    for j in range(m):
        p=next((i for i in range(r,n) if A[i][j]),None)
        if p is None:continue
        A[r],A[p]=A[p],A[r];z=A[r][j]
        for i in range(r+1,n):
            k=A[i][j]/z;A[i]=[a-k*b for a,b in zip(A[i],A[r])]
        r+=1
    return r
def checks(n=7):
    h=F(1,2);u=F(1,3);rho=lam=h
    E=[[(1,h,0,0,'minus',-1),(1,h,0,0,'plus',1)],[(2,h,1,1,'retain',0)],[(3,h,1,1,'retain',0)],[]]
    z=score(E,0);assert z==h*h and score(E,h)==z*(1+h*h)
    g,b,G=null_credit(E);assert g==0 and G['minus']==G['plus']==1 and score(E,1)==F(1,2)
    from math import prod
    s1=lambda d: h+F(1,4)*lam**d
    sf=lambda d:rho**d*(1+lam**d)/2
    s2=lambda d:sf(d+1)/sf(d)
    counts=[]
    for a in [s1,s2]:
        one=[[a(d+k)for k in range(n)]for d in range(n)]
        many=[[prod((a(d+i)for i in range(k)),start=F(1))for k in range(n)]for d in range(n)]
        counts.append((rank(one),rank(many)))
    assert counts==[(2,n),(n,2)]
    return {'matrix_size':n,'ranks_one_step_vs_surviving_histories':counts,'two_read_null_and_stateful_at_half':list(map(str,[z,score(E,h)])),'gradient':str(g),'writer_coefficients':{k:str(v) for k,v in G.items()}}
if __name__=='__main__':
    import json
    print(json.dumps(checks(),sort_keys=True))
