"""Run ONLY on the authorized FIT half; no fit or likelihood score."""
from pretrain_architecture_streaming_object_index_20261231 import *
import hashlib, json, math, resource, sys, time
t0=time.perf_counter()
assert len(sys.argv)==2
with open(sys.argv[1], 'rb') as f:w=f.read()
N=len(w);assert N==1382799
sha=hashlib.sha256(w).hexdigest();assert sha=="342101e20ec452f5ec8d403c8dac274a682a169aba266ec4c7bd9c16fbc13a35"
h=N//3;mid=2*h; a,z=w[:h],w[mid:];rows=[]
for l in (1,2,4,8):
    t=time.perf_counter()
    suffix={z[i:i+l] for i in range(len(z)-l+1)}
    disjoint={a[i:i+l] for i in range(0,len(a)-l+1,l)}
    M=len(disjoint&suffix); del suffix,disjoint
    rows.append(dict(length=l,M=M,statesC1=2*M,visitsC1=2*M*(mid-h+1),statesC2=4*math.comb(M,2),visitsC2=4*math.comb(M,2)*(mid-h+1),wall=time.perf_counter()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    if rows[-1]['visitsC1']>N*N:break
print(json.dumps(dict(N=N,h=h,m=mid,sha256=sha,rows=rows,wall=time.perf_counter()-t0)))
del a,z;t=time.perf_counter()
L,R=nonoverlap(w)
a=dict(read_incidence=int(L.sum()),birth_incidence=int(R.sum()),read_max=int(L.max()),birth_max=int(R.max()),index_wall=time.perf_counter()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
a['censored_probe']=suffix_matches(w)
a['wall_total']=time.perf_counter()-t;a['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps(a))
