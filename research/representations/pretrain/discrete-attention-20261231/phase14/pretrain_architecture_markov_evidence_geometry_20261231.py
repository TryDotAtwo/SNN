"""Markov exponential-family curvature at the neutral model, dropout-free raw causal trace."""
import numpy as np,scipy.linalg,scipy.sparse.linalg,math
from scipy.sparse.csgraph import connected_components
def trace(ds,F):
 X=[];S=[];Y=[];t=[];ids=[];counts=[];ends=[];m=len(F)
 for d,b in enumerate(ds):
    cur=0;cnt=np.bincount(np.frombuffer(b,np.uint8),minlength=256);counts.append(cnt)
    for j,x in enumerate(b):S.append(cur);X.append(x);t.append(j);ids.append(d);cur=F[cur,x];Y.append(cur)
    ends.append(cur)
 return tuple(np.asarray(z,int) for z in (X,S,Y,t,ids,counts,ends))
def kernels(F,P,mask):
 m=len(F);idx=(np.arange(m)[:,None]*m+F).ravel()
 return np.bincount(idx,weights=(P*mask).ravel(),minlength=m*m).reshape(m,m)
def geometry(ds,F,P,tape=None):
 X,S,Y,t,ids,allN,end=tape or trace(ds,F);m=len(F);T=kernels(F,P,np.ones(256));N=len(X);lens=allN.sum(1);J=np.where(allN.sum(0)>0)[0];Ng=allN[:,J];K=len(J)
 if connected_components(T,directed=True,connection='strong',return_labels=False)!=1:
    raise ValueError('Exact PF-curvature constructor requires closed irreducible base; use proper base as fallback.')
 start=np.zeros(m);start[0]=len(end);r=np.bincount(end,minlength=m)-start
 # Unique stationary measure; solve row system plus mass=1, rather than estimate from labels/corpus.
 lhs=np.eye(m)-T.T;lhs[-1]=1;rhs=np.zeros(m);rhs[-1]=1;pi=np.linalg.solve(lhs,rhs)
 assert pi.min()>0 and abs(pi.sum()-1)<1e-8
 A=np.eye(m)-T+pi[None,:];mu=pi@P[:,J];g=np.linalg.solve(A,P[:,J]-mu)
 Z=Ng-lens[:,None]*mu+g[end]-g[0];w=np.linalg.solve(A.T,r);raw_oh=np.eye(256)[:,J];G=np.zeros((K,K));H=Z.T@Z
 for c in range(m):
    M=raw_oh-mu+g[F[c]]-g[c];var=M.T@(P[c,:,None]*M);H+=(w[c]-N*pi[c])*var;G+=pi[c]*var
 H=(H+H.T)/2;G=(G+G.T)/2;evals,e=np.linalg.eigh(H)
 return dict(T=T,pi=pi,J=J,G=G,H=H,Z=Z,lens=lens,end=end,lead=e[:,-1],top=float(evals[-1]))
def PF(T,A,u):
 M=T+(u-1)*A;m=len(M)
 if m<=3:
    l,v=np.linalg.eig(M);i=np.argmax(l.real);h=v[:,i].real;z=float(l[i].real)
 else:
    try:
        l,v=scipy.sparse.linalg.eigs(M,k=1,which='LR',v0=np.ones(m),tol=1e-10);h=v[:,0].real;z=float(l[0].real)
    except scipy.sparse.linalg.ArpackNoConvergence:
        l,v=np.linalg.eig(M);i=np.argmax(l.real);h=v[:,i].real;z=float(l[i].real)
 h=h/h[0];assert h.min()>0 and np.isfinite(h).all();return z,h
def proposal(G):
 J=G['J'];h=G['lead'];order=np.argsort(h,kind='stable');out={}
 for perm in (order,order[::-1]):
    for k in range(1,len(J)+1):
        v=np.zeros(len(J));v[perm[:k]]=1;m=np.zeros(256,bool);m[J[v.astype(bool)]]=True;tag=np.packbits(m).tobytes()
        if tag in out:continue
        S=float(v@G['H']@v);fish=float(v@G['G']@v);den=float(np.square(G['lens']*fish).sum())
        if S<=0 or den<=0:continue
        theta=math.sqrt(S/den)
        # Variance-component moment is only a parameter proposal, clamped to the real encoded binary gate grid.
        q=int(np.clip(np.rint(256/(1+math.exp(-min(theta,40.)))),129,255))
        out[tag]=(m,q,S,fish)
 return list(out.values())
