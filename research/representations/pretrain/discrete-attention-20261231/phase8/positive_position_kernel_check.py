"""Independent direct rational weighted causal history vs lazy log recurrence."""
from positive_position_kernel import *
from random import Random
def direct(d,r,M,v,k,B):
    u=[F(1)]+[F(0)]*(r-1);K=[]
    for t in d:
        K.append(sum(x*y for x,y in zip(v,u)))
        u=[sum(F(M[i][j],D)*u[j] for j in range(r)) for i in range(r)]
    hist=[256]*k;prior=defaultdict(list);ans=np.zeros(4)
    for t,y in enumerate(d):
        key=tuple(hist);z=prior[key];den=sum(K[t-j-1] for j,a in z);num=sum(K[t-j-1] for j,a in z if a==y)
        q=float(num/den) if den else math.exp(B[t]);b=math.exp(B[t])
        for c,g in enumerate((0,.25,.5,.75)):ans[c]+=math.log((1-g)*b+g*q)-math.log(b)
        z.append((t,y));hist=(hist+[y])[-k:] if k else []
    return ans
def test():
    C,_=candidates();rng=Random(11);mx=0;ct=0
    for _ in range(20):
      d=bytes(rng.randrange(6) for _ in range(30));B=bgtrain([d],2);lp=bgtrace(B,d,2);c=rng.sample(C,30)
      for k in range(3):
       for G in setup(c,len(d)):
        z,_=evolve(G,d,lp,k,(0,.25,.5,.75))
        for a,x in zip(z,G[1]):
            b=direct(d,*x,k,lp);mx=max(mx,float(np.max(abs(a-b))));assert np.max(abs(a-b))<1e-10;ct+=1
    print({'direct_rational_kernel_checks':ct,'max_abs_gain_error':mx})
if __name__=='__main__':test()
