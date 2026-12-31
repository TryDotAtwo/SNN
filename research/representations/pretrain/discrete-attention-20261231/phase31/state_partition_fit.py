"""Known context weighting recursion on learned finite Moore-state trees.
Ranking all actual split boundaries by approximate log evidence; exact cert follows.
"""
import numpy as np,math,struct,time,sys,json,hashlib
from pathlib import Path
from scipy.special import gammaln
import shared_decode as C
from bayesian_state_fit import load
LN2=math.log(2)
def priors(cp):
    root,G=C.parse(cp);a,st=C.compile_ac(root,G)
    Q=np.vstack((a['oq'][a['out']],np.asarray(list(a['bos']),dtype=np.uint8)))
    B=[C.numerators(bytes(q))for q in Q]
    return Q,np.asarray(B,dtype=np.uint64)
def ll(N,B,a):
    z=gammaln(B+N)-gammaln(B)
    return np.sum(z,axis=-1)+gammaln(a)-gammaln(a+np.sum(N,axis=-1))
def loghalf(a,b):return np.logaddexp(a,b)-LN2
def fit(cp,events,cap,out,budget):
    start=time.perf_counter();Q,B0=priors(cp);B=B0.astype(float)/2.**64;K,T,x=load(events);assert K==len(Q)
    N=np.bincount(x['q'].astype(int)*256+x['y'],minlength=K*256).reshape(K,256);alpha=32. # already selected causal FIT, fixed across all arms
    L=ll(N,alpha*B,alpha)
    def pooled(S):return float(ll(N[S].sum(axis=0),alpha*B[S].mean(axis=0),alpha))
    def leaf(S):
        z=pooled(S);f=float(L[S].sum())
        return dict(S=S,L=z,F=f,W=float(loghalf(z,f)),split=None)
    def split_candidates(node):
        S=node['S'];n=len(S);best=None;seen=set()
        if n<2:return None
        NN=N[S].sum(axis=0);BB=B[S].sum(axis=0);FF=L[S].sum()
        for j in range(255):
            A=S[np.argsort(Q[S,j],kind='stable')];v=Q[A,j];ends=np.flatnonzero(v[:-1]<v[1:])
            if not len(ends):continue
            # Membership dedup, actual feature and threshold cost identical.
            # Ranking physical integer representation, no predefined thresholds.
            nL=np.cumsum(N[A],axis=0)[ends];bL=np.cumsum(B[A],axis=0)[ends];fL=np.cumsum(L[A])[ends]
            nR=NN-nL;bR=BB-bL;fR=FF-fL;k=ends+1
            # Use direct positive sums for rare near-zero residual B caused by roundoff.
            z=bR<=0
            if z.any():
                for i in np.unique(np.where(z)[0]):bR[i]=B[A[k[i]:]].sum(axis=0)
            pL=ll(nL,alpha*bL/k[:,None],alpha);pR=ll(nR,alpha*bR/(n-k)[:,None],alpha)
            w=loghalf(node['L'],loghalf(pL,fL)+loghalf(pR,fR));i=int(np.argmax(w));val=float(w[i])
            if best is None or val>best[0]:best=(val,j,int(v[ends[i]]),A[:k[i]].copy(),A[k[i]:].copy())
        return best
    def enc(t):
        if t['split'] is None:return b'\0'
        j,h,l,r=t['split'];return bytes([1,j,h])+enc(l)+enc(r)
    def packet(t):return b'BPT1'+struct.pack('<h',5)+enc(t)
    def all_leaves(t,path=()):
        if t['split'] is None:yield path,t
        else:
            yield from all_leaves(t['split'][2],path+(0,));yield from all_leaves(t['split'][3],path+(1,))
    def replacing(t,path,w):
        if not path:return w
        l,r=t['split'][2:];a=replacing(l,path[1:],w)+r['W'] if path[0]==0 else l['W']+replacing(r,path[1:],w)
        return float(loghalf(t['L'],a))
    def apply(t,path,c):
        if not path:
            w,j,h,A,B=c;l,r=leaf(A),leaf(B);t['split']=(j,h,l,r);t['W']=float(loghalf(t['L'],l['W']+r['W']));return
        l,r=t['split'][2:];apply(l if path[0]==0 else r,path[1:],c);t['W']=float(loghalf(t['L'],l['W']+r['W']))
    root=leaf(np.arange(K));print('FINE',-float(root['F'])/LN2,'ROOT',-root['W']/LN2,'wire',len(packet(root)),flush=True)
    Path(out+'_initial.bin').write_bytes(packet(root));trace=[];cache={}
    while len(packet(root))+4<=cap:
        if time.perf_counter()-start>=budget:break
        best=None
        for path,t in all_leaves(root):
            if path not in cache:cache[path]=split_candidates(t)
            b=cache[path]
            if b is None:continue
            w=replacing(root,path,b[0]);gain=(w-root['W'])/LN2-32
            if best is None or gain>best[0]:best=(gain,path,b)
            if time.perf_counter()-start>=budget:break
        if best is None or best[0]<=0:break
        gain,path,c=best;before=root['W'];apply(root,path,c);cache.pop(path,None);cp0=packet(root)
        trace.append(dict(path=path,feature=c[1],threshold=c[2],split_sizes=[len(c[3]),len(c[4])],raw_gain=(root['W']-before)/LN2,priced_gain=gain,wire=len(cp0),bits=-root['W']/LN2,elapsed=time.perf_counter()-start))
        Path(out+'_proposal.bin').write_bytes(cp0);print(trace[-1],flush=True)
        # Preserve interim candidate CP for exact verification and possible rollback.
        Path(out+f'_candidate{len(trace):03d}.bin').write_bytes(cp0)
    if not trace:Path(out+'_proposal.bin').write_bytes(packet(root))
    R=dict(K=K,T=T,alpha=32,base_fine_bits=-float(root['F'])/LN2,proposed_bits=-root['W']/LN2,wire=len(packet(root)),trace=trace,elapsed=time.perf_counter()-start,scope='floating likelihood proposal; exact whole evidence certificate required before acceptance')
    Path(out+'_proposal.json').write_text(json.dumps(R,indent=2));print('DONE',R,flush=True)
    # Save only exact state-byte sufficient counts and fixed base priors for certifier.
    with open(out+'_sufficient.bin','wb') as f:
        f.write(struct.pack('<II',K,T));f.write(Q.tobytes());f.write(B0.astype('<u8').tobytes());f.write(N.astype('<u4').tobytes())
if __name__=='__main__':fit(Path(sys.argv[1]).read_bytes(),sys.argv[2],int(sys.argv[3]),sys.argv[4],float(sys.argv[5]))
