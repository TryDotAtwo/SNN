"""Independent direct two-digit enumeration validation of conformance matrix.
Only existing frozen native CPs, no corpus. Run from root scratch with the
conformance module restored as pretrain_critic_native_conformance_20261231.py.
"""
from pretrain_critic_native_conformance_20261231 import ABI,Native,Compiler,F,Path,time,json,sha256
def run():
 start=time.perf_counter();out={}
 for op,path,h,o in ABI:
  wire=Path(path).read_bytes();assert sha256(wire).hexdigest()==h
  p=Native.load(wire);c=Compiler(p,op,True);r=Compiler(p,op,False)
  a=F(0);b=F(0);n=0
  for x in range(10,100):
   for y in range(10,100):
    if op=='minus' and x<y:continue
    X,Y=str(x).encode(),str(y).encode();Z=str(x+y if op=='plus' else x-y).encode()
    a+=p.greedy(X,Y)==Z;b+=p.likelihood(X,Y,Z);n+=1
  assert n==c.count(2,2) and a==c.total(2,2) and b==r.total(2,2)
  out[op]=dict(pairs=n,mode_correct=int(a),exact_weighted_sum_equal=True)
 print(json.dumps(dict(cases=out,seconds=time.perf_counter()-start)))
if __name__=='__main__':run()
