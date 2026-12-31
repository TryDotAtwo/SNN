import math
from gsm_raw_arithmetic import basefit,OPS
from pretrain_value_arithmetic_bridge import ValueLM,collect
from pretrain_value_deploy import Memory
from pretrain_value_selector import parse,choice
from pretrain_value_run_law import logratio,DIG
def check():
 docs=[b'5+2=7; 1+1=2; earlier 7 ends 2',b'2+3=6; 2+3=5;',b'13+1=14; 13+2=1',b'18+2=20; 20+4=24; reused: 20;',b'1.3+1=2.3; x',b'1+2=3. 1+2=3;']
 B=basefit(docs,2);rules=[(b'+',b'=',b';',OPS.index('add'),255/256,None)];lm=ValueLM(B,2,rules);E=M=0.;C=0;ns=0;nc=0
 for d,(rows,L,G,mom) in zip(docs,collect(docs,lm)):
  for w in [b'VX1\x01\x00\xf0',b'VX1\x02\x00\x97',b'VX1\x02\x01\xfc']:
   start=ValueLM(B,2,rules);r=Memory(w);expected=L;mom2=[];real=0
   for gap,y,c,lp,h,n in rows:
    src,a=choice(parse(w),gap,h,n);expected+=logratio(lp,src,y,a,c)
   for t,x in enumerate(d):
    v=start.vec();sm=sum(v[i] for i in DIG)
    M=max(M,abs(sm-math.exp(start.logclass(True))),abs(sum(v[i] for i in range(256) if i not in DIG)-math.exp(start.logclass(False))))
    q=r.observe(x,v);real+=math.log(q);start.observe(x)
    if start.ready is not None:
     mom2.append((t+1,start.ready,start.ready_tag));r.ops.append(start.ready)
   assert mom2==mom;E=max(E,abs(real-expected));C+=1
  ns+=len(mom);nc+=1
 assert E<1e-8 and M<1e-12
 assert ns==7,ns
 return {'doc_models':C,'complete_recognized_integer_producers':ns,'max_full_raw_nats_error':E,'max_digit_class_error':M}
if __name__=='__main__':print(check())