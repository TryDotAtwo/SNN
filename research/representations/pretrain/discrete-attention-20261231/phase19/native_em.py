"""Raw causal finite-mixture EM with exact integer M-step ticket exchange.
Frozen learned native proposal interfaces, common WB context mixture;
conditional-marker draws use geometric rejection latent augmentation.
No source labels in probability law or M-step.
"""
import math,hashlib,json,time,heapq,sys
from collections import defaultdict,Counter
import numpy as np
from mixed_native_lm import load_docs,split,proposals,base_arrays,ratios,schedule,increments,cpwire
from gsm_raw_arithmetic import basefit
from gsm_arithmetic_deploy import packbase,unpackbase
from pretrain_record_objects_offer import Offer
def nested(d):return int.from_bytes(hashlib.sha256(b'native-em-v1'+d).digest(),'big')%5
def active_events(d,L,M,E,S,a=256,b=256,order=1):
    end=0
    for pos,la,lb,ga,gb,ra,rb in ratios(d,L,M,E):
        if pos<end or not (ga or gb):continue
        end=pos+max(la,lb)
        ga*=a/256;gb*=b/256
        # zero ratios for nonmatching native emissions
        x=math.log(ga)+ra+(math.log1p(-gb) if order else 0) if ga else -math.inf
        y=math.log(gb)+rb+(math.log1p(-ga) if not order else 0) if gb else -math.inf
        z=math.log1p(-ga)+math.log1p(-gb)
        den=float(np.logaddexp(np.logaddexp(x,y),z))
        yield pos,la,lb,math.exp(x-den),math.exp(y-den),den
def counts(D,EE,B,S):
    C=defaultdict(Counter);J=defaultdict(float);tot=0.;events=0;nbytes=0
    maxmask=(1<<32)-1
    for (_,d),E in zip(D,EE):
        L,M=base_arrays(d,B,S=S);weights=np.ones(len(d));rejection=defaultdict(float)
        gain=0.
        for pos,la,lb,wa,wb,v in active_events(d,L,M,E,S):
            gain+=v;events+=1
            if wa:weights[pos:min(pos+la,len(d))]-=wa
            if wb:
                # lb includes conditional delimiter; if censored, no delimiter/rejections
                stop=pos+lb-1
                weights[pos:min(stop,len(d))]-=wb
                if stop<len(d):
                    assert d[stop] in S
                    rejection[stop]+=wb/M[stop]
        tot-=float(L[-1])+gain;nbytes+=len(d)
        h=k=0
        for i,y in enumerate(d):
            key=(k,h)
            if weights[i]<-1e-10:raise ValueError('negative mass')
            C[key][y]+=max(0.,float(weights[i]))
            j=rejection.get(i)
            if j:J[key]+=j
            h=((h<<8)|y)&maxmask;k=min(4,k+1)
    # latent WB row mixture coefficients, based on fixed initial totals/support
    R=defaultdict(Counter);rej=defaultdict(float)
    for (k,h),ys in C.items():
        path=[];p=1.
        for m in range(k,0,-1):
            K=(m,h&((1<<(8*m))-1));row=B.get(K)
            if row:
                n,z,_=row;path.append((K,p/(n+z)));p*=z/(n+z)
        n,_,_=B[(0,0)];path.append(((0,0),p/(n+128)))
        j=J.get((k,h),0.)
        if j:
            for K,w in path:rej[K]+=j*w
        for y,w in ys.items():
            if not w:continue
            f=[v*(B[K][2].get(y,0)+(.5 if K[0]==0 else 0)) for K,v in path]
            z=math.fsum(f)
            for (K,v),a in zip(path,f):
                if a:R[K][y]+=w*a/z
    # rejected draws assigned to WB row directly (p cancels)
    for K,w in rej.items():
        c=B[K][2];root=K[0]==0
        for y in (range(256) if root else c):
            if y not in S:R[K][y]+=w*(c.get(y,0)+(.5 if root else 0))
    return R,tot,events,nbytes
def mrow(c,w,n,root):
    # old support held fixed except smoothed root can have any of 256 symbols.
    keys=list(range(256)) if root else list(c)
    if len(keys)==1:return Counter(c),0
    l=0 if root else 1;alpha=.5 if root else 0.
    v=[float(w.get(k,0.)) for k in keys]
    if max(v)==0:return Counter(c),0
    # continuous lower bounded geometric optimum via water-filling; floor feasible.
    a=[l]*len(keys);rem=n-l*len(keys);live=set(range(len(keys)))
    while live:
        total=math.fsum(v[i] for i in live)
        if not total:break
        mult=(rem+(l+alpha)*len(live))/total
        remove=[i for i in live if mult*v[i] <= l+alpha]
        if not remove:
            for i in live:a[i]=max(l,math.floor(mult*v[i]-alpha))
            break
        live.difference_update(remove)
    def inc(i):return v[i]*math.log1p(1/(a[i]+alpha))
    def dec(i):return v[i]*math.log1p(1/(a[i]-1+alpha)) if a[i]>l else math.inf
    # exact discrete concave allocation: missing tickets plus any improving exchange.
    while sum(a)>n:
        i=min(range(len(keys)),key=dec);a[i]-=1
    pq=[(-inc(i),i) for i in range(len(keys))];heapq.heapify(pq)
    for _ in range(n-sum(a)):
        _,i=heapq.heappop(pq);a[i]+=1;heapq.heappush(pq,(-inc(i),i))
    # Continuous seed generally already optimal. Strict improving exchange until boundary condition.
    while True:
        i=max(range(len(keys)),key=inc);j=min(range(len(keys)),key=dec)
        if i==j or inc(i)<=dec(j):break
        a[i]+=1;a[j]-=1
    out=Counter({k:x for k,x in zip(keys,a) if x})
    assert sum(out.values())==n
    return out,sum(abs(out.get(k,0)-c.get(k,0)) for k in keys)
def mstep(B,R):
    Q={};moves=0;changed=0
    for K,(n,z,c) in B.items():
        cc,u=mrow(c,R.get(K,{}),n,K[0]==0)
        Q[K]=(n,z if K[0] else len(cc),cc)
        moves+=u;changed+=bool(u)
    return Q,moves//2,changed
def score(D,EE,B,S,both=True):
    nll=0.;gain=0.;by=defaultdict(float);N=0
    for (s,d),E in zip(D,EE):
        L,M=base_arrays(d,B,S=S)
        g=sum(v for *_,v in active_events(d,L,M,E,S)) if both else 0.
        x=-float(L[-1])-g;nll+=x;gain+=g;by[s]+=x;N+=len(d)
    return dict(nll=nll,native_gain=gain,by=dict(by),bytes=N,bpb=nll/(N*math.log(2)))
def save(B,aw,cw,ow,name,both=True):
    w=cpwire([packbase(B,4)],256 if both else 0,256 if both else 0,1 if both else 0,aw,cw,ow)
    open(name+'.bin','wb').write(w)
    return dict(wire=len(w),sha=hashlib.sha256(w).hexdigest(),name=name)
def go():
    t=time.perf_counter()
    D=[(s,d) for s,d in load_docs() if split(d)!=0]
    F=[(s,d) for s,d in D if nested(d)!=0];V=[(s,d) for s,d in D if nested(d)==0]
    aw=open('gsm_joint.bin','rb').read();cw=open('gsm_compose.bin','rb').read();ow=open('record_offer.bin','rb').read()
    S=tuple(Offer(ow).delimiters)
    B=basefit([d for s,d in F],4);E=[proposals(d,aw,cw,ow) for s,d in F]
    print('split',[(s,sum(a==s for a,d in F),sum(len(d) for a,d in F if a==s),sum(a==s for a,d in V)) for s in range(3)],'rows',len(B),'marker',S,'time',time.perf_counter()-t,flush=True)
    B0=B;u=save(B,aw,cw,ow,'EM_off',False);v=save(B,aw,cw,ow,'EM_initial',True)
    R,l,ev,N=counts(F,E,B,S);old=l+v['wire']*8*math.log(2);print('initial',v,l,ev,N,'priced',old,'time',time.perf_counter()-t,flush=True)
    trail=[];i=0
    while True:
        i+=1;Q,m,c=mstep(B,R);q=save(Q,aw,cw,ow,'EM_candidate',True)
        r,l,ev,N=counts(F,E,Q,S)
        cost=l+q['wire']*8*math.log(2)
        row=dict(i=i,moves=m,changed=c,proper_nll=l,priced=cost,wire=q['wire'],sha=q['sha'],time=time.perf_counter()-t,accepted=bool(cost<old))
        trail.append(row);print('step',row,flush=True)
        if cost>=old:break
        B,R,old=Q,r,cost;v=save(B,aw,cw,ow,'EM_trained',True)
        if not m:break
        # Resource bound from prior full cycle elapsed, reserve evaluation and artifact.
        # 20 min active direction is user's limit; no next full cycle if cost exceeds remainder.
        elapsed=time.perf_counter()-t
        cycle=elapsed-(trail[-2]['time'] if len(trail)>1 else 0.)
        if elapsed+cycle>=1000:break
    if not any(z['accepted'] for z in trail):v=save(B,aw,cw,ow,'EM_trained',True)
    freeze=dict(off=u,initial=save(B0,aw,cw,ow,'EM_initial',True),trained=v,trail=trail)
    open('native_em_freeze.json','w').write(json.dumps(freeze,indent=2));print('FROZEN',freeze,flush=True)
    # Evaluate only once on newly partitioned conditional DEV after frozen.
    VE=[proposals(d,aw,cw,ow) for s,d in V]
    result=dict(freeze=freeze,off=score(V,VE,B0,S,False),initial=score(V,VE,B0,S),trained=score(V,VE,B,S),seconds=time.perf_counter()-t)
    open('native_em_result.json','w').write(json.dumps(result,indent=2));print('RESULT',result,flush=True)
if __name__=='__main__':go()
