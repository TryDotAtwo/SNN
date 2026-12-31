"""One generic representation-program support birth: PPM-C + frozen AEX1.
Shared causal route, proper expert observation evidence, exact whole-price sign.
"""
import math,sys,time,json,struct,hashlib,subprocess
from pathlib import Path
import numpy as np
from bayesian_state_fit import load,counts
from scipy.special import logsumexp
def parse(b):
    assert b[:4]==b'AEX1';J,=struct.unpack_from('<H',b,4);p=6;E=[];k=[]
    for _ in range(J):
        a,g=struct.unpack_from('<hB',b,p);p+=3;z=None
        if g:z,=struct.unpack_from('<h',b,p);p+=2
        w,=struct.unpack_from('<H',b,p);p+=2;E.append((a,g,z));k.append(w)
    assert p==len(b) and sum(k)==256;return E,k
def packet(E,k):
    E=[x for x,w in zip(E,k)if w];k=[int(w)for w in k if w];z=bytearray(b'APX1'+struct.pack('<H',len(E)))
    for (a,g,b),w in zip(E,k):
        z+=struct.pack('<hB',a,g)
        if g==1:z+=struct.pack('<h',b)
        if g==2:z+=struct.pack('<I',b)
        z+=struct.pack('<H',w)
    return bytes(z)
def fit(path,base,ppm,out,cap,budget):
    st=time.perf_counter();old=Path(base).read_bytes();E,k=parse(old);P=Path(ppm).read_bytes();assert P[:4]==b'PPM1';order,slots=struct.unpack_from('<BI',P,4)
    K,T,x=load(path);q=x['q'].astype(int);y=x['y'].astype(int);B=x['b'].astype(float)/2.**64;n,c=counts(K,T,x);N=np.arange(T);C=np.zeros(T,np.int64)
    for v in np.unique(y):
        I=np.flatnonzero(y==v);C[I]=np.arange(len(I))
    L=[]
    for a,g,b in E:
        A=2.**a;num=A*B+c;den=A+n
        if g:
            W=2.**b;num+=W*C;den+=W*N
        L.append(np.bincount(q,weights=np.log(num)-np.log(den),minlength=K))
    z=json.loads(subprocess.check_output(['./program_mixture_cert',path,'PPMLOG',str(order),str(slots*12)]));L.append(np.array(z['logs_bits'])*math.log(2));E.append((order,2,slots));k.append(0)
    L=np.array(L).T
    def obj(w):
        a=np.flatnonzero(w)
        if not len(a):return -math.inf
        return float(np.sum(logsumexp(L[:,a]+np.log(np.asarray(w)[a]/256)[None,:],axis=1)))/math.log(2)
    old_score=obj(k);K0=np.asarray(k,np.int32);trail=[]
    assert math.isfinite(old_score)
    while time.perf_counter()-st<budget:
        base_score=obj(K0);base_price=base_score-8*len(packet(E,K0));best=(base_price,None,None)
        for i,wi in enumerate(K0):
            if not wi:continue
            for j in range(len(K0)):
                if i==j or (not K0[-1] and j!=len(K0)-1):continue
                def f(t):
                    w=K0.copy();w[i]-=t;w[j]+=t;return obj(w)
                lo,hi=0,int(wi)
                while lo<hi:
                    m=(lo+hi)//2
                    if f(m+1)>f(m):lo=m+1
                    else:hi=m
                for t in {lo,1,int(wi),max(0,int(wi)-1)}:
                    if not 0<t<=wi:continue
                    w=K0.copy();w[i]-=t;w[j]+=t;b0=packet(E,w)
                    if len(b0)>cap:continue
                    v=f(t)-8*len(b0)
                    if v>best[0]:best=(v,w,(i,j,t))
            if time.perf_counter()-st>=budget:break
        if best[1] is None:break
        K0=best[1];trail.append(dict(transfer=best[2],priced_bits=-best[0]))
    b=packet(E,K0);new_score=obj(K0);assert math.isfinite(new_score)
    r=dict(PPM_order=order,PPM_arena=slots*12,ppm_used=z['used_bytes'],ppm_dropped=z['dropped'],old_wire=len(old),proposal_wire=len(b),raw_gain=new_score-old_score,priced_gain=new_score-old_score-8*(len(b)-len(old)),tickets=K0.tolist(),experts=E,proposal_wall=time.perf_counter()-st,rank_trail=trail,rank='active-ticket log-domain logsumexp')
    if len(b)<=cap and K0[-1]>0 and r['priced_gain']>0 and any(K0[:-1]):
        trial=Path(out+'_trial.bin');trial.write_bytes(b);cd='APX1-v1-'+hashlib.sha256(Path(path).read_bytes()).hexdigest();cert=json.loads(subprocess.check_output(['./program_mixture_cert',path,base,str(trial),cd]));r['cert']=cert
        if cert['exact_cmp_new_vs_old']>0:Path(out+'.bin').write_bytes(b);r['accepted']=True
    r.setdefault('accepted',False);r['seconds']=time.perf_counter()-st;Path(out+'.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':fit(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]),float(sys.argv[6]))
