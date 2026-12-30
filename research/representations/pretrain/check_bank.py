"""One native/reference comparison, including all four actions and reset."""
import json
import numpy as np
from bank import Bank, Events
from counterfactual import Rule, best_rewrites, log_scores


def check():
    e=Events([2,0,1,0,2,1,0,2,1,1],[1,0,2,1,2,0,1,0,2,1],
             [1,0,0,0,0,0,1,0,0,0],[1,1,1,1,0,1,1,1,1,1])
    b=Bank.memoryless(e,4,3,0)
    # None of these expected updates are hardcoded. Compare both scores
    # and decisions to the reference already checked by literal replay.
    b.rules[:,:,0]=(np.arange(4)[:,None]+np.arange(3)[None,:])%4
    b.rules[:,:,2]=(b.rules[:,:,1]+1)%3
    b=Bank.unpack(b.pack(),b.H,b.K,b.V)
    _,r=log_scores(b.H,e.N)
    wt=np.array([(r[int(y)+1]-r[int(y)]) if mask else 0
                 for y,mask in zip(e.y,e.use)],np.int64)
    for row in b.rules:
        ref=best_rewrites(e.x,e.y,wt.tolist(),[Rule(*map(int,p)) for p in row],np.flatnonzero(e.reset))
        out=np.empty_like(row)
        gain=np.empty(b.K,np.int64)
        assert b.lib.changes(e.n,b.K,*e.args,wt.ctypes.data,row.ctypes.data,
                             out.ctypes.data,gain.ctypes.data)==0
        for k in ref:
            assert ref[k]==(int(gain[k]),Rule(*map(int,out[k]))),(ref,k,gain,out)
    m0=b.evaluate(e)
    stat=b.fit_step(e)
    m1=b.evaluate(e)
    assert m1["nll"] <= m0["nll"]+1/stat["scale"]
    assert b.unpack(b.pack(),b.H,b.K,b.V).evaluate(e)==m1
    return {"native_decisions":b.K*b.H,"match":True,"sweep":stat,"start":m0,"end":m1}


if __name__=="__main__":
    print(json.dumps(check()))
