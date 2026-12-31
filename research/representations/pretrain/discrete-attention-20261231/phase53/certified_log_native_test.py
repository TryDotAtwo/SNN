from certified_log_native import *
from random import Random
r=Random(5);N=0
for _ in range(80):
 R=[[(r.randrange(1,128),r.randrange(-20,21))for _ in range(r.randrange(0,15))]for j in range(r.randrange(2,20))]
 assert native_select(R)[0]==select(R)[0];N+=1
R=[[(r.randrange(1,65),r.randrange(-100,101))for _ in range(100)]for j in range(1500)]
a=time.perf_counter();j,d=native_select(R);b=time.perf_counter()-a
a=time.perf_counter();k,u=select(R);c=time.perf_counter()-a
assert j==k
print({'small':N,'native':b,'python_intervals':c,'native_details':d})
