"""Alternating exact accepted key toggles and global query/exponent proposals.
Compare learned key set to strong all-key incumbent. Physical four encodings.
"""
import sys,math,struct,time,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from bayesian_state_fit import load,counts
from additive_attention_fit import readbay
def setwire(S,K):
    s=np.asarray(sorted(S),np.int32);D=np.zeros(K,np.uint8);D[s]=1;C=np.flatnonzero(D==0)
    b=[b'\0'+struct.pack('<H',len(s))+s.astype('<u2').tobytes(),b'\1'+np.packbits(D,bitorder='little').tobytes(),b'\3'+struct.pack('<H',len(C))+C.astype('<u2').tobytes()]
    if len(s)==K:b.append(b'\2')
    return min(b,key=lambda v:(len(v),v))
def packet(base,e,V,U,K):
    return b'AQM1'+struct.pack('<H',len(base))+base+struct.pack('<Hh',1,e)+setwire(V,K)+setwire(U,K)
def parse(b,K):
    assert b[:4]==b'AQM1';n,=struct.unpack_from('<H',b,4);base=b[6:6+n];a=6+n;k,e=struct.unpack_from('<Hh',b,a);assert k==1;a+=4
    def rd(a):
        m=b[a];a+=1
        if m==2:return tuple(range(K)),a
        if m==1:
            z=np.unpackbits(np.frombuffer(b[a:a+(K+7)//8],np.uint8),bitorder='little')[:K];return tuple(np.flatnonzero(z)),a+(K+7)//8
        n,=struct.unpack_from('<H',b,a);a+=2;S=tuple(int(x[0])for x in struct.iter_unpack('<H',b[a:a+2*n]))
        if m==3:S=tuple(sorted(set(range(K))-set(S)))
        else:assert m==0
        return S,a+2*n
    V,a=rd(a);U,a=rd(a);assert a==len(b);return base,e,V,U
def fit(path,initial,out,budget,cap):
    start=time.perf_counter();K,T,x=load(path);raw=Path(initial).read_bytes();base,e,V,U=parse(raw,K);q=x['q'].astype(int);y=x['y'].astype(int);P=x['b'].astype(float)/2.**64;E=readbay(base,K);n,c=counts(K,T,x);a=np.exp2(E[q].astype(float));num=a*P+c;den=a+n;l0=np.log2(num)-np.log2(den);Y=[np.flatnonzero(y==v)for v in np.unique(y)];freq=np.bincount(q,minlength=K);active=np.flatnonzero(freq)
    h=math.ceil(math.log2(T+1));lo=-(62-max(int(E.max()),h));hi=62-h-max(0,-int(E.min()))
    def history(V):
        b=np.isin(q,V).astype(np.int64);N=np.cumsum(b)-b;C=np.zeros(T,np.int64)
        for I in Y:z=b[I];C[I]=np.cumsum(z)-z
        return N,C
    def gain(N,C,e):
        r=2.**e;z=np.log2(num+r*C)-np.log2(den+r*N)-l0
        return np.bincount(q,weights=z,minlength=K)
    def propose(N,C,V):
        best=None
        for w in range(lo,hi+1):
            G=gain(N,C,w)
            for Q in (np.flatnonzero(G>0),np.flatnonzero(G>16),np.arange(K)):
                if not len(Q):continue
                b=packet(base,w,V,Q,K)
                if len(b)>cap:continue
                v=float(G[Q].sum())-8*len(b)
                if best is None or v>best[0]:best=(v,w,tuple(map(int,Q)),b)
        return best
    curr=Path(out+'.bin');curr.write_bytes(raw);trail=[];tried=0
    N,C=history(V);G=gain(N,C,e);U=tuple(map(int,U));value=float(G[list(U)].sum())-8*len(raw)
    def accept(b,kind):
        p=Path(out+'_trial.bin');p.write_bytes(b);r=json.loads(subprocess.check_output(['./additive_attention_cert',path,str(curr),str(p)]))
        trail.append(dict(kind=kind,cert=r))
        if r['exact_cmp_new_vs_old']>0:curr.write_bytes(b);print('ACCEPT',kind,r,flush=True);return True
        return False
    while time.perf_counter()-start<budget:
        # Joint variable update by exact actual score at fixed U,e, exhaustive
        # single-key toggle proposals as time permits; no global claim.
        best=None;S=set(V);u=np.isin(q,U);r=2.**e;N0=den+r*N;C0=num+r*C;old=np.log2(C0)-np.log2(N0)
        for k in active:
            if time.perf_counter()-start>=budget:break
            k=int(k);sgn=-1 if k in S else 1;V1=tuple(sorted(S^{k}));n1,c1=history([k]);G1=np.log2(C0+sgn*r*c1)-np.log2(N0+sgn*r*n1);delta=float((G1[u]-old[u]).sum());b=packet(base,e,V1,U,K)
            tried+=1
            if len(b)>cap:continue
            val=delta-8*(len(b)-len(curr.read_bytes()))
            if best is None or val>best[0]:best=(val,k,sgn,V1,b,n1,c1)
        if best is None or best[0]<=0:break
        _,k,sgn,V1,b,n1,c1=best
        if not accept(b,'key removal'if sgn<0 else 'key addition'):break
        V=V1;N+=sgn*n1;C+=sgn*c1;G=gain(N,C,e)
        z=propose(N,C,V)
        if z and accept(z[3],'joint query membership/exponent'):
            _,e,U,_=z
        print('PROGRESS',len(V),len(U),e,time.perf_counter()-start,flush=True)
    f=curr.read_bytes();r=dict(K=K,wire=len(f),initial_wire=len(raw),key_members=len(V),removed=sorted(set(range(K))-set(V)),query_members=len(U),e=e,trace=trail,tried=tried,seconds=time.perf_counter()-start,sha=hashlib.sha256(f).hexdigest(),scope='exact accepted alternating one-key changes and full per-query/exponent proposal; no global optimum')
    Path(out+'.json').write_text(json.dumps(r,indent=2));print('FROZEN',r,flush=True)
if __name__=='__main__':fit(sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5]))
