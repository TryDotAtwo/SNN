"""Exact linear evidence and conditional-floor tests for finite latent program interfaces."""
from fractions import Fraction as F
def dot(a,b):return sum((F(x)*F(y) for x,y in zip(a,b)),F(0))
def independent(pi,nu):return [F(x)*F(y) for x in pi for y in nu]
def marginals(m,n):
    return [[F((i==r) if r<m else (j==r-m)) for i in range(m) for j in range(n)] for r in range(m+n)]
def ker(rows,d):
    # Returns exact basis of equality-preserving directions; no positivity box needed infinitesimally
    # when pivot Γ is strictly positive. No one-sided inequality claims from a bare nullspace.
    z=[[F(x) for x in row] for row in rows];idx=[];k=0
    for j in range(d):
        p=next((r for r in range(k,len(z)) if z[r][j]),None)
        if p is None:continue
        z[p],z[k]=z[k],z[p];v=z[k][j];z[k]=[x/v for x in z[k]]
        for r,row in enumerate(z):
            if r!=k and row[j]:
                t=row[j];z[r]=[u-t*v for u,v in zip(row,z[k])]
        idx.append(j);k+=1
    out=[]
    for j in sorted(set(range(d))-set(idx)):
        v=[F(0)]*d;v[j]=1
        for p,row in zip(idx,z):v[p]=-row[j]
        out.append(v)
    return out
def improving_direction(pi,nu,evidence,protected_context_mass=()):
    # Evidence[d][i*n+j] is full likelihood of the observed raw doc under frozen i,j.
    # Protected context probability equality imposed only for supplied finite observable contexts.
    q=independent(pi,nu);assert all(x>0 for x in q)
    c=[F(0)]*len(q)
    for w in evidence:
        p=dot(w,q)
        if p<=0:raise ValueError('observed document outside baseline support')
        c=[v+F(t)/p for v,t in zip(c,w)]
    for u in ker(marginals(len(pi),len(nu))+list(protected_context_mass),len(q)):
        v=dot(u,c)
        if v:return u if v>0 else [-x for x in u]
    return None
def floor_row(prompt,answer_joint,q):
    if len(prompt)!=len(answer_joint):raise ValueError('shape')
    return [F(z)-F(q)*F(p) for p,z in zip(prompt,answer_joint)]
def checks():
    # Equal vs unequal latent program states induce different raw context law.
    pi=nu=[F(1,2)]*2;q=independent(pi,nu);same=[1,0,0,1]
    h1=[F(1,4)+F(t,2) for t in same];h2=[1-v for v in h1];yes=[F(1,8)]*4
    pos=[F(1,2),F(0),F(0),F(1,2)]
    assert improving_direction(pi,nu,[yes,yes]) is None
    cond=lambda k:dot(k,yes)**2/(dot(k,h1)*dot(k,h2))
    assert cond(pos)/cond(q)==F(4,3)
    for h in (h1,h2):
        a=F(1,4);r=floor_row(h,yes,a)
        assert dot(q,r)==0
        assert (dot(pos,r)>=0)==(dot(pos,yes)/dot(pos,h)>=a)
    d=improving_direction(pi,nu,[h1]);assert d is not None and dot(d,h1)>0
    assert improving_direction(pi,nu,[h1],[h1]) is None
    return dict(raw_training_gain=0,conditional_ratio='4/3',joint_gradient_changes_under_valid_signal=True,
                context_protection_prunes_spurious_change=True)
