from fractions import Fraction as F
from temporal_positions import Trace
from temporal_opt import Objective,Candidate,implicit_window
from temporal_test import brute_score
from random import Random
import json
def run():
    R=Random(176);n=0
    for _ in range(50):
        T=R.randrange(3,20);tr=Trace([(R.randrange(2),R.randrange(2),F(1,2))for t in range(T)])
        # Monotone actual test code length, feasible integer multiples of3.
        def price(x):return (2+x//7)if x%3==0 else None
        def minprice(a,b):
            x=((a+2)//3)*3
            return (x,price(x))if x<=b else None
        O=Objective([tr]);v,c,u,L=implicit_window(O,0,30,price,minprice)
        z=max(brute_score([tr],((1,w,F(1)),),F(1),price(w))for w in range(31)if price(w)is not None)
        assert v.fraction()==u.fraction()==z;n+=1
    tr=Trace([(0,y,F(1,2))for y in (0,0,0,1,0,1,1,0)])
    O=Objective([tr]);v,c,u,L=implicit_window(O,0,10**9,lambda w:8,lambda a,b:(a,8))
    z=max(brute_score([tr],((1,w,F(1)),),F(1),8)for w in range(tr.T+1))
    assert v.fraction()==u.fraction()==z and L['complete']
    assert L['rectangle_nodes']<100
    return {'implicit_sparse_feasible_optima':n,'billion_window_domain':L,'winner':c.key}
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
