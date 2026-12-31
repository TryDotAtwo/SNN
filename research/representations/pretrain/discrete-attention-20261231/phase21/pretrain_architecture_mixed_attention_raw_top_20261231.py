"""Full causal CHT1+FWA1 action certificates for a frozen old-shard plus exact mutable suffix.
Only needs the actual FWA1 Model codec, decode_cht, hrow, vari and shared trained checkpoints.
"""
from collections import Counter
import hashlib,base64,time,json
import numpy as np
class JointRead:
 def __init__(self,e,V,tt):
    self.V=V.tolist();self.g=tt;self.sd=[];self.pair={}
    for row in e:
        b=[1+256*v for v in row];s=[0]*256
        for y,v in enumerate(b):s[self.V[y]]+=v
        # Apart from lexical tie groups, only most probable symbol per spelling class can ever win.
        tops={}
        for y,grp in enumerate(self.V):
            if grp not in tops or b[y]>b[tops[grp]]:tops[grp]=y
        props=sorted(tops.values());self.sd.append((b,s,props))
 def arg(self,state,N,D):
    b,s,props=self.sd[state];yn=0;best=-1;den=1
    for y in props:
        G=self.V[y];dy=s[G];num=(256-self.g)*b[y]*D*dy+65536*self.g*b[y]*N[G]
        if num*den>best*dy:yn,best,den=y,num,dy
    return yn
 def coeff(self,state,a):
    ki=state,a
    if ki in self.pair:return self.pair[ki]
    b,s,props=self.sd[state];A=self.V[a];out=[]
    # Most plausible rivals first (proposal order affects latency only).
    for v in sorted((b0 for b0 in props if b0!=a),key=lambda y:-b[y]):
        B=self.V[v];assert A!=B
        c=(256-self.g)*(b[a]-b[v])*s[A]*s[B]
        ca=c+65536*self.g*b[a]*s[B];cb=c-65536*self.g*b[v]*s[A]
        out.append((v,B,c,ca,cb))
    self.pair[ki]=out;return out
 def cert(self,state,a,L,H,dl,dh):
    A=self.V[a];la=L[A];ha=H[A];n=0
    for v,B,c,ca,cb in self.coeff(state,a):
        # Distinct spelling groups (within one, largest fixed B_y is best under all states).
        lb=L[B];hb=H[B];n+=1
        worst=c*((dl-la-lb) if c>=0 else (dh-ha-hb))+ca*(la if ca>=0 else ha)+cb*(lb if cb>=0 else hb)
        if worst<0 or (worst==0 and v<a):return False,n
    return True,n
 def raw_base_only(self,state):
    b,s,props=self.sd[state];a=max(props,key=lambda y:b[y]);A=self.V[a];bgok=True
    for v,B,c,ca,cb in self.coeff(state,a):
        # Against an arbitrary distribution of memory spellings the least coefficient is attained at rival's group.
        w=min(c,ca,cb)
        if w<0 or (w==0 and v<a):bgok=False;break
    return a,bgok
 def support_only(self,state,a,S,ds,nold,m,M,supp):
    A=self.V[a];sa=S[A]
    for v,B,c,ca,cb in self.coeff(state,a):
        sb=S[B];available=([c] if len(supp)>int(A in supp)+int(B in supp) else [])+([ca] if A in supp else [])+([cb] if B in supp else [])
        oldmin=min(available)
        worst=c*(ds-sa-sb)+ca*sa+cb*sb+oldmin*nold*(m if oldmin>=0 else M)
        if worst<0 or (worst==0 and v<a):return False
    return True
def full_top(raw,fw,tw,page=4096):
    assert len(raw)%page==0
    half=page//2;A=Model(fw);E,V,ids,par,g=decode_cht(tw);M=np.int64(1)<<E;Y=JointRead(A.e,V,g)
    bg_only=[Y.raw_base_only(state) for state in range(len(A.e))]
    tally=Counter();tim=Counter();snap=[];exact_sizes=[];delta_peaks=[];oldwire=[]
    for offset in range(0,len(raw),page):
        block=raw[offset:offset+page];A.reset();q=256
        H=np.zeros((257,256),dtype=np.int64)
        for x in block[:half]:
            H[q,V[x]]+=1;A.observe(x);q=x
        old=H.sum(axis=0);live=np.flatnonzero(H.sum(axis=1)).tolist()
        # Access old support through charged presence bitmap; upper/lower shape exact over OUTER modeled supports.
        ms=M[:,live].min(1);Ms=M[:,live].max(1);eh=M@H
        rem={k:len(vari(k))*2+len(hrow(H[k])) for k in live} # request id, response id, row
        needs=[tuple(k for k in live if M[j,k]!=ms[j]) for j in range(257)]
        pooled=4+1+33+len(hrow(old));cold=sum(len(vari(k))+len(hrow(H[k])) for k in live)
        oldwire.append(pooled);exact_sizes.append(cold)
        G=np.zeros(256,dtype=np.int64);add=np.zeros((257,256),dtype=np.int64)
        req_new=[[(k,int(M[j,k])-1) for k in range(257) if M[j,k]!=1] for j in range(257)]
        cm=set();bm=set();bgmemo=set();supmemo=set();supp=set(np.flatnonzero(old).tolist());v0=min(supp);before=tally.copy()
        for x in block[half:]:
            time0=time.perf_counter();S=G.copy()
            for k,m in req_new[q]:S+=m*add[k]
            ll=(S+ms[q]*old).tolist();hh=(S+Ms[q]*old).tolist()
            dl=sum(ll);dh=sum(hh);prov=Y.arg(A.state,ll,dl)
            tim['proxy_and_bounds_s']+=time.perf_counter()-time0
            t=time.perf_counter();bact,bcert=bg_only[A.state];ds=sum(S.tolist())
            if bcert:sact=bact;scert=True
            else:
                alt=S.tolist();alt[v0]+=int(ms[q])*half;sact=Y.arg(A.state,alt,sum(alt))
                scert=Y.support_only(A.state,sact,S.tolist(),ds,half,int(ms[q]),int(Ms[q]),supp)
            tim['strong_no_hist_reference_s']+=time.perf_counter()-t
            t=time.perf_counter()
            if scert:ok=True;n=0;assert prov==sact
            elif ms[q]==Ms[q]:ok=True;n=0
            else:ok,n=Y.cert(A.state,prov,ll,hh,dl,dh)
            tim['certificate_after_strong_reference_s']+=time.perf_counter()-t
            t=time.perf_counter();trueold=eh[q];z=(S+trueold).tolist();exact=Y.arg(A.state,z,sum(z))
            tim['reference_argmax_s']+=time.perf_counter()-t
            if ok:assert prov==exact
            need=set(needs[q]);sv=sum(rem[k] for k in need);bm|=need
            if not ok:cm|=need
            if not bcert:bgmemo|=need
            if not scert:supmemo|=need
            if bcert:assert bact==exact
            if scert:assert sact==exact
            tally['B_only_cert']+=bcert;tally['strong_no_old_value_counts_cert']+=scert
            tally['B_only_nomemo_bytes']+=0 if bcert else sv
            tally['strong_no_old_value_counts_nomemo_bytes']+=0 if scert else sv
            tally['queries']+=1;tally['potential_remote']+=int(bool(need));tally['all_certified']+=ok
            tally['certified_with_nonconstant_old']+=ok and bool(need)
            tally['proxy_wrong_if_unchecked']+=prov!=exact;tally['could_have_used_proxy_but_uncertified']+=(not ok and prov==exact)
            tally['rival_tests']+=n;tally['exact_reference_no_memo_bytes']+=sv
            tally['certified_no_memo_bytes']+=0 if ok else sv;tally['roaming_misses']+=int(not ok and bool(need))
            G[V[x]]+=1;add[q,V[x]]+=1;A.observe(x);q=x
        tally['B_only_fullmemo_bytes']+=sum(rem[k] for k in bgmemo);tally['strong_no_counts_fullmemo_bytes']+=sum(rem[k] for k in supmemo)
        tally['all_memo_bytes_base']+=sum(rem[k] for k in bm);tally['all_memo_bytes_cert']+=sum(rem[k] for k in cm)
        delta_peaks.append(sum(len(vari(int(k)))+len(hrow(add[k])) for k in np.flatnonzero(add.sum(axis=1))))
        snap.append(dict(tally-before))
    return dict(tally=dict(tally),perpage=snap,CPU_seconds=dict(tim),old_pooled_bytes=oldwire,old_remote_rowbank_bytes=exact_sizes,
                exact_current_delta_end_sparse_rowbytes=delta_peaks,raw_sha=hashlib.sha256(raw).hexdigest(),fwa_sha=hashlib.sha256(fw).hexdigest(),cht1_hex=tw,
                context_page=page,epoch_boundary=half,wrong_served=0,rows_in_emission_cache=len(Y.pair))
