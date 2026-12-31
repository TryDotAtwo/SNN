"""Exact integer scalar shared-weight piecewise-affine recurrence, polynomial quotient vs direct."""
from random import Random
def trim(p):
    p=list(p)
    while len(p)>1 and p[-1]==0:p.pop()
    return tuple(p) if p else (0,)
def sum_p(a,b):
    return trim([(a[i] if i<len(a) else 0)+(b[i] if i<len(b) else 0) for i in range(max(len(a),len(b)))])
def scale(a,k):return trim([k*x for x in a])
def shift(a):return (0,)+a if any(a) else (0,)
def evaluate(p,x):
    a=0
    for k in reversed(p):a=a*x+k
    return a
def modulus(C):
    p=(1,)
    for x in C:p=sum_p(shift(p),scale(p,-x))
    return p
def rem(a,m):
    z=list(a)
    while len(z)>=len(m):
        q=z[-1];k=len(z)-len(m)
        for j,v in enumerate(m):z[k+j]-=q*v
        z.pop()
    return trim(z)
def run(M,U,b,tape,C,clip=None):
    # s' = clamp((M+theta U)s + observed injection b_t); all integers.
    r=len(M); groups=[(tuple(C),tuple((x,) for x in b))];traj=[];counts=[]
    for add in tape:
        new=[]
        for S,p in groups:
            z=[]
            for i in range(r):
                v=(add[i],)
                for j in range(r):v=sum_p(v,sum_p(scale(p[j],M[i][j]),shift(scale(p[j],U[i][j]))))
                z.append(v)
            parts={}
            for x in S:
                q=tuple(evaluate(v,x) for v in z)
                mask=tuple(0 if v<0 else 2 if clip is not None and v>clip else 1 for v in q)
                parts.setdefault(mask,[]).append(x)
            for mask,T in parts.items():
                m=modulus(T)
                pp=tuple(rem(v if k==1 else (0,) if k==0 else (clip,),m) for v,k in zip(z,mask))
                new.append((tuple(T),pp))
        groups=new;counts.append(len(groups))
        traj.append({x:tuple(evaluate(v,x) for v in p) for S,p in groups for x in S})
    return traj,counts
def direct(M,U,b,tape,x,clip):
    p=b;traj=[]
    for z in tape:
        q=[z[i]+sum((M[i][j]+x*U[i][j])*p[j] for j in range(len(M))) for i in range(len(M))]
        p=tuple(max(0,v) if clip is None else min(clip,max(0,v)) for v in q);traj.append(p)
    return traj
def test():
    rng=Random(157);checks=0;maxg=0
    for r in range(1,5):
      for n in range(1,10):
        for _ in range(40):
          rr=lambda: rng.randrange(-2,3)
          M=[[rr() for j in range(r)] for i in range(r)];U=[[rr() for j in range(r)] for i in range(r)]
          C=sorted(rng.sample(range(-9,10),n));b=tuple(rr() for i in range(r));tape=[tuple(rr() for i in range(r)) for t in range(12)]
          clip=rng.choice([None,3,7]);a,c=run(M,U,b,tape,C,clip);maxg=max(maxg,max(c))
          for x in C:
            q=direct(M,U,b,tape,x,clip);assert q==[t[x] for t in a];checks+=len(q)
    print({'exact_candidate_state_time_checks':checks,'max_groups':maxg})
if __name__=="__main__":test()
