"""All-input weighted-source identifiability / 256-byte horizon check on a trained SLM1 file; no corpus or fitting. Python3+NumPy."""
import struct,hashlib,time,math,json
from fractions import Fraction as F
from decimal import Decimal as D,localcontext,ROUND_FLOOR,ROUND_CEILING
import numpy as np
EXPECTED='de61cd6c051ed784ef95395c9315cb340ddd841e6f25e148b684c30cdf528c37'
def parse(cp):
    assert cp[:4]==b'SLM1' and hashlib.sha256(cp).hexdigest()==EXPECTED;n,=struct.unpack_from('<H',cp,4);a=list(cp[6:6+n]);s,o=struct.unpack_from('<HH',cp,6+n);k=n+int(n<256);pos=10+n;out=[]
    for sh in ((s,k),(k,o),(o,s,s),(s,)):
        N=math.prod(sh);z=np.frombuffer(cp,dtype=np.uint8,offset=pos,count=(N+1)//2);v=np.empty(2*len(z),np.uint8);v[::2]=z&15;v[1::2]=z>>4
        out.append(v[:N].reshape(sh));pos+=len(z)
    assert pos==len(cp);return a,s,o,out
def fr(q):
    r=[]
    for v in q.reshape(-1,q.shape[-1]):
        a=[1<<int(x) for x in v];d=sum(a);r.append([F(x,d) for x in a])
    return r
def rows(q):
    v=np.exp2(q.astype(float));return v/v.sum(axis=-1,keepdims=True)
def mv(a,M):return [sum((v*b for v,b in zip(a,c)),0) for c in zip(*M)]
def dec(r):return D(r.numerator)/r.denominator
def longbounds(E,pi,As,ids,length,precision):
    S=len(pi);K=len(E[0]);a,b,x=ids
    def coupled(rounding):
        with localcontext() as c:
            c.prec=precision;c.rounding=rounding
            M={k:[[dec(E[i][k]*As[k][i][j]) for j in range(S)] for i in range(S)] for k in {a,b,x}}
            dE=[[dec(v) for v in row]for row in E];d0=[dec(v) for v in pi];C=[]
            for i in (a,b):
                h=mv(d0,M[i])
                for _ in range(length):h=mv(h,M[x])
                C.append((sum(h),mv(h,dE)))
            return C
    lo=coupled(ROUND_FLOOR);hi=coupled(ROUND_CEILING)
    def legs(d,opp,rounding):
        with localcontext() as c:
            c.prec=precision;c.rounding=rounding
            return [[v/x[0] for v in u[1]]for u,x in zip(d,opp)]
    L=legs(lo,hi,ROUND_FLOOR);U=legs(hi,lo,ROUND_CEILING)
    with localcontext() as c:
        c.prec=precision;c.rounding=ROUND_FLOOR;lb=sum(max(D(0),L[0][k]-U[1][k],L[1][k]-U[0][k])for k in range(K))/2
        c.rounding=ROUND_CEILING;ub=sum(max(D(0),U[0][k]-L[1][k],U[1][k]-L[0][k])for k in range(K))/2
    return lb,ub,[(x[0],y[0])for x,y in zip(lo,hi)]
def run(cp):
    now=time.perf_counter();alpha,S,O,q=parse(cp);E,G,T,pi=map(rows,q);K=len(G);A=np.einsum('xo,oij->xij',G,T);prior=pi@E;frz=prior[:,None]*np.einsum('i,xij,jy->xy',pi,A,E,optimize=True);dyn=np.einsum('i,ix,xij,jy->xy',pi,E,A,E,optimize=True);c=dyn-frz
    assert abs(dyn.sum()-1)<1e-12 and abs(frz.sum()-1)<1e-12 and np.all(dyn>0) and np.all(frz>0)
    x,y=np.unravel_index(np.argmax(abs(c)),c.shape);x,y=int(x),int(y)
    Ex,Gx,Tx,P=map(fr,q);P=P[0];p=[sum(P[i]*Ex[i][u] for i in range(S)) for u in range(K)];assert sum(p)==1;cat={raw:i for i,raw in enumerate(alpha)};oov=256-len(alpha)
    def raw_p(b):
        return p[cat[b]] if b in cat else p[-1]/oov
    best=sorted(range(256),key=lambda b:(-raw_p(b),b))[:2];v,w=[cat.get(b,K-1) for b in best]
    def op(z):return [[sum((Gx[z][o]*Tx[o*S+i][j] for o in range(O)),F(0)) for j in range(S)]for i in range(S)]
    As={k:op(k) for k in {x,v,w}};ex=[sum(As[x][i][j]*Ex[j][y] for j in range(S))for i in range(S)];z=sum(P[i]*(Ex[i][x]-p[x])*ex[i] for i in range(S));assert z and abs(float(z)-c[x,y])<1e-14
    def representative(c):return alpha[c] if c<len(alpha) else min(set(range(256))-set(alpha))
    div=(oov if x==len(alpha) else 1)*(oov if y==len(alpha) else 1);zr=z/div
    t=time.perf_counter();precision=32;attempts=[]
    while True:
        L,U,pm=longbounds(Ex,P,As,[v,w,v],254,precision);attempts.append(precision)
        if L>0 and L.adjusted()==U.adjusted():break
        if time.perf_counter()-t>18:break # bounded diagnostic; return honest partial enclosure. No altered prefix.
        precision*=2
    def outward(a,lower):
        with localcontext() as c:c.prec=6;c.rounding=ROUND_FLOOR if lower else ROUND_CEILING;return str(+a)
    return dict(checkpoint=EXPECTED,states=S,operators=O,categories=K,wire=len(cp),prior_raw_top2=best,
      two_byte=dict(all_raw_pairs=65536,grouped_pairs=K*K,first_nonzero_order=2,shortest_witness_length=2,example_raw=[representative(x),representative(y)],categorical_relative_formula='Pdyn_theta(x,y)-Pfr_theta(x,y)=theta^2 Cxy; ABI OOV equal splits',exact_raw_coefficient=str(zr),example_raw_delta=float(zr),dyn_vs_frozen_TV=float(abs(c).sum()/2),KL_dyn_vs_frozen_nats=float((dyn*np.log1p(c/frz)).sum()),quartic_coefficient_nats=float((c*c/(prior[:,None]*prior[None,:])).sum()/2),check_coeff_other_than_witness='all-array metrics float64; witness sign and coefficient exact rational'),
      final_byte=dict(prefix_length=255,shared_suffix_length=254,repeat_raw_byte=best[0],different_first_raw_bytes=best,TV_lower=outward(L,True),TV_upper=outward(U,False),prefix_probability_bounds=[[outward(i,True),outward(j,False)] for i,j in pm],precision_attempts=attempts,guaranteed_nonzero=L>0,interval_cpu_s=time.perf_counter()-t),
      wall_s=time.perf_counter()-now,scope='same source parameters, all 2-byte raw laws computed without text; 256-byte clock respected. No real-data quality or useful large-context claim.')
if __name__=='__main__':
    import sys
    print(json.dumps(run(open(sys.argv[1],'rb').read()),sort_keys=True))
