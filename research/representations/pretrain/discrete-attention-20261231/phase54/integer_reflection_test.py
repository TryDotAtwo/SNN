from integer_reflection_step import *
from rational_positional_shift import realize,metric
from adaptive_signed_precision import round_dyadic
from random import Random
r=Random(0);N=0
for _ in range(100):
 w=tuple(F(r.randrange(-5,6),r.randrange(1,7))for i in range(3))
 l=tuple(F(r.randrange(-5,6),r.randrange(1,7))for i in range(3))
 C=compile_reflection(w,l);X=tuple(r.randrange(-100,100)for i in range(3));p=r.randrange(10);q=r.randrange(10)
 y,ok,b=integer_op(C,X,p,q,8)
 z=reflection(tuple(F(x,1<<p)for x in X),w,l)
 assert tuple(F(a,1<<q)for a in y)==tuple(round_dyadic(a,q)for a in z);N+=1
K=[F(1),F(3,5),F(-7,25),F(-117,125)]
M=realize(K);C=[compile_reflection(w,l)for w,l in M.R];v=M.v
X=tuple(int(a)for a in v);assert X==v
p=0;x=v;m=F(0);n=0;f=0;mx=0;eps=F(1,100)
for t in range(1,1001):
 x=M.apply(x);X,p,z=step(M,C,X,p,t,eps);n+=z['native'];f+=z['fallback'];mx=max(mx,z['max_bits'])
 e=tuple(a-F(b,1<<p)for a,b in zip(x,X));q=metric(M.G,e,e);assert q<=eps**2;m=max(m,q)
print({'controls':N,'rank':M.rank,'reflections':len(C),'precision_end':p,'max_error2':float(m),'native_eligible':n,'fallback':f,'max_bit_bound':mx})
