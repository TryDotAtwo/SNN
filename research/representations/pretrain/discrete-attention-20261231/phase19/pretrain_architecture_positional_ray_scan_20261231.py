def firstray(raw,b,P):
    # Every representable non-OFF CP has ≥1 ticket. Along each atom ray the objective is concave.
    # Thus a nonpositive first raw step rules out every larger one on the same ray, no derivative approximation.
    from collections import Counter
    bests={};ct=Counter();maxraw={};short={}
    for mode in [0,1]:
        winner=(0.,None);mx=(-1e99,None);first=(-1e99,None)
        for d in range(1,P):
            key=(mode,d);f=atom(raw,b,P,key)/b-1
            s=float(np.log1p(f/256).sum())
            if s>first[0]:first=(s,d)
            if s<=0:continue
            ct[mode]+=1;left,right=1,255
            while right-left>1:
                mid=(left+right)//2
                if np.sum(f/(256+mid*f))>0:left=mid
                else:right=mid
            g,k=max((float(np.log1p(f*t/256).sum()),t) for t in (left,right))
            if g>mx[0]:mx=(g,(d,k))
            c=g-8*math.log(2)*len(packpos({key:k}))
            if c>winner[0]:winner=(c,(d,k))
        bests[mode]=winner;maxraw[mode]=mx;short[mode]=first
    return dict(best_paid=bests,best_unpaid=maxraw,positive_first=dict(ct),best_first=short)
