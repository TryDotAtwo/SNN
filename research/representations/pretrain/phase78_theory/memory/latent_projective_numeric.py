"""Deploy one actual parameter assignment of certified symbolic
graph; preserve factor graph/physical aliases, no flat joint expansion."""
from fractions import Fraction as F
from latent_capture_factor import Factor,State,Work
from stack_condition_core import uv,pq
class Numeric:
    def __init__(self,G,d):
        A=G.A;C={};self.Z=A.eval(G.Z,d,C);self.live=dict(G.live);self.state=None
        if not self.Z:return
        D={};R=[]
        for c in G.C:
            n=A.eval(c.norm,d,C)
            if not n:raise RuntimeError("positive event with zero component")
            Fs=tuple(f.numeric(A,d,C)for f in c.factors)
            Fs=(Fs[0].scale(1/n),)+Fs[1:]
            for f in Fs:
                for j,v in enumerate(f.scope):
                    if not f.rows:raise RuntimeError("active empty factor")
                    D[v]=max(D.get(v,0),1+max(x[j]for x,p in f.rows))
            R.append((c.scope,Fs))
        self.state=State(D,R)
    def marginal(self,names,W):
        if self.state is None:raise ValueError("absent event")
        names=tuple(sorted(set(names)))
        if not set(names)<=set(self.live):raise ValueError("dead semantic name")
        q=self.state.marginal(tuple(self.live[v]for v in names),W);ix=tuple(q.scope.index(self.live[v])for v in names)
        return Factor(names,tuple((tuple(x[i]for i in ix),p)for x,p in q.rows))
    def wire(self):
        # Actual named numeric deployment payload. External base,
        # control/raw archive and model code separately charged.
        if self.state is None:return b'NPG1'+pq(self.Z)+uv(0)
        w=self.state.wire()
        return b'NPG1'+pq(self.Z)+uv(len(w))+w+uv(len(self.live))+b''.join(uv(k)+uv(v)for k,v in sorted(self.live.items()))
