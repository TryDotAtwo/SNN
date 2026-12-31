"""Conventional quantized GRU control; no DEV accessed during train."""
import hashlib, json, math, struct, sys, time, resource
import numpy as np
DOC=256
BDOC=16
LN2=math.log(2)
def shapes(K,h):
    return [(K+1,h)]*3+[(h,h)]*3+[(h,)]*3+[(h,K),(K,)]
def wire_size(n,h):
    K=n+int(n<256)
    return 4+2+n+2+sum(4+math.prod(s) for s in shapes(K,h))
def init(K,h):
    rng=np.random.default_rng(0)
    p=[]
    for i,s in enumerate(shapes(K,h)):
        if len(s)==2:p.append((rng.normal(size=s)*math.sqrt(2/sum(s))).astype(np.float32))
        else:p.append(np.zeros(s,dtype=np.float32))
    return p
def pack(alphabet,h,p):
    cp=bytearray(b'QGR1')+struct.pack('<H',len(alphabet))+bytes(alphabet)+struct.pack('<H',h)
    for a in p:
        maxabs=float(np.max(np.abs(a))); scale=np.float32(maxabs/127) if maxabs else np.float32(1)
        q=np.rint(a/scale).clip(-127,127).astype(np.int8)
        cp+=struct.pack('<f',float(scale))+q.tobytes()
    assert len(cp)==wire_size(len(alphabet),h)
    return bytes(cp)
def unpack(cp):
    assert cp[:4]==b'QGR1';n=struct.unpack_from('<H',cp,4)[0];a=list(cp[6:6+n]);h=struct.unpack_from('<H',cp,6+n)[0]
    K=n+int(n<256);pos=8+n;p=[]
    for s in shapes(K,h):
        scale,=struct.unpack_from('<f',cp,pos);pos+=4
        m=math.prod(s);p.append(np.frombuffer(cp,dtype=np.int8,count=m,offset=pos).astype(np.float32).reshape(s)*np.float32(scale));pos+=m
    assert pos==len(cp)
    return a,h,p
def ids(raw,a):
    assert len(raw)%DOC==0
    n=len(a);K=n+int(n<256);m=np.zeros(256,dtype=np.int32)+n
    m[np.asarray(a)]=np.arange(n)
    y=m[np.frombuffer(raw,dtype=np.uint8)].reshape(-1,DOC).T
    x=np.empty_like(y);x[0]=K;x[1:]=y[:-1]
    return x,y
def sig(z):return 1/(1+np.exp(-z))
def vec(p,h,x):
    Ez,Er,En,Wz,Wr,Wn,bz,br,bn,O,bo=p
    u=sig(Ez[x]+h@Wz+bz); r=sig(Er[x]+h@Wr+br)
    n=np.tanh(En[x]+(r*h)@Wn+bn)
    H=h*(1-u)+n*u
    l=H@O+bo; l-=np.max(l,axis=-1,keepdims=True); e=np.exp(l); den=e.sum(axis=-1,keepdims=True)
    return H,u,r,n,l-np.log(den),e/den
def score(cp,raw):
    a,h,p=unpack(cp);x,y=ids(raw,a);state=np.zeros((x.shape[1],h),np.float32);nll=0.
    b=np.arange(x.shape[1])
    for xt,yt in zip(x,y):
        state,_,_,_,ll,_=vec(p,state,xt)
        nll-=np.sum(ll[b,yt],dtype=np.float64)
    if len(a)<256: nll+=int((y==len(a)).sum())*math.log(256-len(a))
    return nll/LN2
def chunk(p,h,x,y):
    # Exact gradient for the declared complete BPTT graph with fixed starting state.
    Wz,Wr,Wn=p[3:6];O=p[-2];b=np.arange(x.shape[1]);cache=[];nll=0.
    for xt,yt in zip(x,y):
        H,u,r,n,ll,e=vec(p,h,xt)
        nll-=np.sum(ll[b,yt],dtype=np.float64)
        e[b,yt]-=1
        cache.append((xt,h,H,u,r,n,e));h=H
    g=[np.zeros_like(a) for a in p];dhnext=np.zeros_like(h)
    for xt,hp,H,u,r,n,dy in reversed(cache):
        dh=dy@O.T+dhnext;g[-2]+=H.T@dy;g[-1]+=dy.sum(0)
        du=dh*(n-hp);dn=dh*u;dhprev=dh*(1-u)
        dn0=dn*(1-n*n)
        drh=dn0@Wn.T;dr=drh*hp;dhprev+=drh*r
        dz0=du*u*(1-u);dr0=dr*r*(1-r)
        g[3]+=hp.T@dz0;g[4]+=hp.T@dr0;g[5]+=(r*hp).T@dn0
        g[6]+=dz0.sum(0);g[7]+=dr0.sum(0);g[8]+=dn0.sum(0)
        np.add.at(g[0],xt,dz0);np.add.at(g[1],xt,dr0);np.add.at(g[2],xt,dn0)
        dhnext=dhprev+dz0@Wz.T+dr0@Wr.T
    return h,nll,g
def selfcheck():
    p=[a.astype(np.float64) for a in init(4,3)]
    x=np.array([[4,4],[1,0],[2,3],[0,2]]);y=np.array([[1,0],[2,3],[0,2],[3,1]])
    h=np.zeros((2,3),dtype=np.float64);H,loss,g=chunk(p,h,x,y)
    worst=0.0;n=0;eps=1e-5
    for j,a in enumerate(p):
      for k in np.ndindex(a.shape):
        was=a[k];a[k]=was+eps;plus=chunk(p,h,x,y)[1];a[k]=was-eps;minus=chunk(p,h,x,y)[1];a[k]=was
        worst=max(worst,abs((plus-minus)/(2*eps)-g[j][k]));n+=1
    assert worst < 1e-7,(worst,n)
    print(json.dumps({'gradient_cells':n,'max_abs_finite_difference':worst}),flush=True)
def train(raw,cap,seconds,output):
    start=time.perf_counter();sec=lambda:time.perf_counter()-start
    a=sorted(set(raw));K=len(a)+int(len(a)<256);h=1
    while wire_size(len(a),h+1)<=cap:h+=1
    if wire_size(len(a),h)>cap:raise ValueError('cap too small')
    p=init(K,h);m=[np.zeros_like(a) for a in p];v=[np.zeros_like(a) for a in p]
    x,y=ids(raw,a);updates=0;epochs=0;best=float('inf');bestcp=None;history=[]
    def freeze():
      nonlocal best,bestcp
      cp=pack(a,h,p);sc=score(cp,raw)
      if sc<best:best=sc;bestcp=cp
      row={'epoch':epochs,'updates':updates,'nll_bits':sc,'best':best,'sec':sec()}
      history.append(row);print(json.dumps(row),flush=True)
    freeze()
    rng=np.random.default_rng(0)
    seen=0
    while sec()<seconds:
        order=rng.permutation(x.shape[1]);complete=True;did=False
        for j0 in range(0,len(order),BDOC):
            if sec()>=seconds:complete=False;break
            ii=order[j0:j0+BDOC];xx=x[:,ii];yy=y[:,ii]
            state=np.zeros((len(ii),h),np.float32)
            state,ls,g=chunk(p,state,xx,yy);updates+=1;did=True;nn=yy.size;seen+=nn
            # Same actual complete minibatches, same Adam defaults as quantized study.
            # Natural-log gradient normalized by ln2 for matched bits objective.
            for j in range(len(p)):
                grad=g[j]/(nn*LN2);m[j]=0.9*m[j]+0.1*grad;v[j]=0.999*v[j]+0.001*grad*grad
                mh=m[j]/(1-0.9**updates);vh=v[j]/(1-0.999**updates);p[j]-=0.001*mh/(np.sqrt(vh)+1e-8)
        epochs+=int(complete)
        if did:freeze()
        if not complete:break
    with open(output,'wb') as f:f.write(bestcp)
    print(json.dumps({'type':'FIT','alphabet':a,'hidden':h,'parameters':sum(a.size for a in p),'wire':len(bestcp),'cap':cap,'best_train_nll_bits':best,'best_train_bpb':best/len(raw),'updates':updates,'epochs':epochs,'gradient_bytes':seen,'time':sec(),'peak_rss_kb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'sha256':hashlib.sha256(bestcp).hexdigest(),'trace':history}),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':selfcheck()
    elif sys.argv[1]=='train':train(open(sys.argv[2],'rb').read(),int(sys.argv[3]),float(sys.argv[4]),sys.argv[5])
    elif sys.argv[1]=='eval':
        t=time.perf_counter();raw=open(sys.argv[2],'rb').read();cp=open(sys.argv[3],'rb').read();n=score(cp,raw)
        print(json.dumps({'type':'EVAL','size':len(raw),'wire':len(cp),'nll_bits':n,'bpb':n/len(raw),'sec':time.perf_counter()-t,'rss':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'sha256':hashlib.sha256(cp).hexdigest()}))

