from symbolic_masks import *
import itertools,json,random
full=half=hits=0
for aa, length in [(2,8),(3,6)]:
    al=range(aa)
    for n in range(length+1):
        for w in itertools.product(al,repeat=n):
            x=bytes(w);r=ranges(x);seps=list(itertools.product([0,1],repeat=aa));actual={}
            for bits in seps:
                m=sum(z<<i for i,z in enumerate(bits));gold=literal_oracle(x,[i for i in al if m>>i&1])
                assert coverage(n,r,fixed=m)==gold,(x,bits,r,gold);actual[m]=gold;full+=1;hits+=sum(gold)
            for vals in itertools.product([-1,0,1],repeat=aa):
                p=sum(1<<j for j,v in enumerate(vals) if v==1);z=sum(1<<j for j,v in enumerate(vals) if v==0)
                targ=[any(ts[i] for m,ts in actual.items() if m&p==p and not m&z) for i in range(n)]
                assert coverage(n,r,present=p,absent=z)==targ;half+=1
print(json.dumps(dict(full_mask_stream_combinations=full,partial_mask_stream_combinations=half,positive_actual_token_predictions=hits)))