def fitadd(raw,b,P,one,w=None):
    # At a frozen incumbent enumerate every atom and every attainable transfer of unused BG tickets.
    # Positive first-step screen is complete for this one-coordinate addition even if the existing atom is repriced.
    # Paid size of this form does not decrease with strictly positive transfer. No multivariate optimality claim.
    w=dict(w or {});runs=[]
    while sum(w.values())<255:
        q=mixture(raw,b,P,w);r=255-sum(w.values());old=len(packpos(w));win=(0.,None,0,0.)
        npos=0;wall=time.perf_counter()
        for m in range(1 if one else 2):
            for d in range(1,P):
                j=(m,d);f=(atom(raw,b,P,j)-b)/q/256
                first=float(np.log1p(f).sum())
                if first<=0:continue
                npos+=1;left,right=1,r
                while right-left>1:
                    k=(left+right)//2
                    if (f/(1+k*f)).sum()>0:left=k
                    else:right=k
                new,k=max((float(np.log1p(t*f).sum()),t) for t in (left,right))
                nw=w.copy();nw[j]=nw.get(j,0)+k;gain=new-8*math.log(2)*(len(packpos(nw))-old)
                if gain>win[0]:win=(gain,j,k,new)
        runs.append(dict(best=win,sitepositive=npos,seconds=time.perf_counter()-wall))
        if win[1] is None:break
        _,j,k,_=win;w[j]=w.get(j,0)+k
    return w,runs
