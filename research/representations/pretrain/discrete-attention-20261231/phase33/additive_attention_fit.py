"""Exact paid feature births from all active key candidates under wall budget.
Query membership optimum conditional on fixed key/exponent is separable;
FP ranks, arbitrary-integer exact full-stream product verifies every commit.
"""
import math,struct,time,sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from bayesian_state_fit import load,counts
def readbay(b,K):
    assert b[:4]==b'BAS1';e,n=struct.unpack_from('<hH',b,4);assert len(b)==8+4*n
    E=np.full(K,e,np.int16)
    for q,a in struct.iter_unpack('<Hh',b[8:]):E[q]=a
    return E
def setwire(S,K):
    s=np.asarray(sorted(S),np.int32);sparse=b'\0'+struct.pack('<H',len(s))+s.astype('<u2').tobytes()
    if len(s)==K:return b"\2"
    D=np.zeros(K,np.uint8);D[s]=1;dense=b'\1'+np.packbits(D,bitorder='little').tobytes()
    return min((sparse,dense),key=lambda v:(len(v),v))
def wire(base,features,K):
    if not features:return base
    return b'AQM1'+struct.pack('<H',len(base))+base+struct.pack('<H',len(features))+b''.join(struct.pack('<h',e)+setwire(V,K)+setwire(U,K)for e,V,U in features)
def fit(path,basepath,cap,out,budget):
    st=time.perf_counter();K,T,x=load(path);base=Path(basepath).read_bytes();E=readbay(base,K);q=x['q'].astype(int);y=x['y'].astype(int);P=x['b'].astype(float)/2.**64;n,c=counts(K,T,x);alpha=np.exp2(E[q].astype(float));den=alpha+n;num=alpha*P+c
    freq=np.bincount(q,minlength=K);ordered=np.argsort(-freq,kind='stable');Y=[np.flatnonzero(y==v)for v in np.unique(y)]
    # Physical 128-bit direct accumulator proposal range; certified generic core
    # uses arbitrary precision, with no assumption on actual exponent values.
    histbits=math.ceil(math.log2(T+1));shift=max(0,-int(E.min()));amin=-(62-max(int(E.max()),histbits));amax=62-histbits-shift
    assert amin<=amax
    def history(V):
        b=np.isin(q,V).astype(np.int64);N=np.cumsum(b)-b;C=np.zeros(T,np.int64)
        for I in Y:
            z=b[I];C[I]=np.cumsum(z)-z
        return N,C
    def chooseU(gain,V,e,features,replace=None):
        best=None;oldlen=len(wire(base,features,K))
        # Dense fixed bitmap or sparse IDs. Under hard cap, sparse top-k
        # is exact for equal 2-byte IDs once gains are known.
        fixed=8+len(base) if not features else oldlen
        avail=cap-fixed-2-len(setwire(V,K))-3
        elig=np.flatnonzero(gain>16);mx=max(0,avail//2)
        if len(elig)>mx:elig=elig[np.argsort(-gain[elig],kind='stable')[:mx]]
        for U in (np.flatnonzero(gain>0),elig):
            if not len(U):continue
            f=(e,tuple(map(int,V)),tuple(map(int,U)))
            F=features+[f]if replace is None else features[:replace]+[f]+features[replace+1:]
            w=wire(base,F,K)
            if len(w)>cap:continue
            raw=float(gain[U].sum());val=raw-8*(len(w)-oldlen)
            if best is None or val>best[0]:best=(val,raw,F,w)
        return best
    def evaluate(V,num,den,features):
        N,C=history(V);L0=np.log2(num)-np.log2(den);res=None
        for e in range(amin,amax+1):
            r=2.**e;z=np.log2(num+r*C)-np.log2(den+r*N)-L0;G=np.bincount(q,weights=z,minlength=K)
            t=chooseU(G,V,e,features)
            if t is not None and (res is None or t[0]>res[0]):res=t
        return res
    F=[];current=wire(base,F,K);Path(out+'.bin').write_bytes(current);trace=[];tried=0;accepted=0
    while time.perf_counter()-st<budget:
        best=None
        # First screen all active key states until actual cost budget; no unsupported
        # state can affect history, hence excluded exactly. Existing feature keysets
        # may be grown after birth by exact same score machinery below.
        for a in ordered:
            if not freq[a]or time.perf_counter()-st>=budget:break
            v=evaluate([int(a)],num,den,F);tried+=1
            if v and (best is None or v[0]>best[0]):
                best=v;print('PROPOSAL',tried,'gain',v[0],'raw',v[1],'key',int(a),'query',len(v[2][-1][2]),'e',v[2][-1][0],'wire',len(v[3]),'wall',time.perf_counter()-st,flush=True)
        if best is None or best[0]<=0:break
        trial=Path(out+'_trial.bin');trial.write_bytes(best[3])
        r=json.loads(subprocess.check_output(['./additive_attention_cert',path,out+'.bin',str(trial)]))
        trace.append(dict(kind='birth',proposal_gain=best[0],certificate=r,feature=best[2][-1],tried=tried))
        if r['exact_cmp_new_vs_old']<=0:break
        F=best[2];current=best[3];Path(out+'.bin').write_bytes(current);accepted+=1;print('ACCEPT',r,flush=True)
        e,V,U=F[-1];N,C=history(V);M=np.isin(q,U);num+=M*(2.**e)*C;den+=M*(2.**e)*N
        # Remaining wall determines whether another birth is justified; no fixed
        # feature count, no repeated scan if wall already consumed.
    result=dict(states=K,T=T,exponent_range=[amin,amax],cap=cap,base_wire=len(base),wire=len(current),accepted=accepted,candidate_key_sets=tried,features=F,trace=trace,seconds=time.perf_counter()-st,sha=hashlib.sha256(current).hexdigest(),scope='single-key feature initializations; query optimal subset for each physical mode based on FP proposals, exact full acceptance; no global kernel optimum')
    Path(out+'.json').write_text(json.dumps(result,indent=2));print('FROZEN',result,flush=True)
if __name__=='__main__':fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],float(sys.argv[5]))
