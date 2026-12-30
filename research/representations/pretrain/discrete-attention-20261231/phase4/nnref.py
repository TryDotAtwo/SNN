"""Two-block causal self-attention on raw bytes, independent reference, not a new model.
Training requires autograd==1.8.0 and NumPy; restore/score only needs NumPy. CPU only.
Run as python nn.py TRAINED_CHECKPOINT [cap in bytes]; exercise fixed complete raw TRAIN.
Auxiliary factorbench, factorfit imports are confined to the experiment driver below.
"""
import hashlib,json,math,struct,time,sys,resource
import numpy as N
def jd(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def spec(alphabet,d):
    K=len(alphabet);v=K+(K<256)
    return dict(fmt='softmax-gpt-byte-v1',alphabet=alphabet,d=d,heads=2,blocks=2,v=v,other_uniform=True,sinusoidal=10000,layernorm_epsilon=1e-5,ff_expansion=4)
def shapes(c):
    d,v=c['d'],c['v'];sh=[('E',v+1,d),('b',v)]
    for _ in range(c['blocks']):
        sh += [('g',d),('b',d),('W',d,3*d),('b',3*d),('W',d,d),('b',d),('g',d),('b',d),('W',d,4*d),('b',4*d),('W',4*d,d),('b',d)]
    return sh+[('g',d),('b',d)]
def init(c,rng):
    def one(x):
        tag,*dims=x
        if tag in ['E','W']:return rng.normal(0,(2/sum(dims))**.5,size=dims)
        return N.ones(dims) if tag=='g' else N.zeros(dims)
    return N.concatenate([one(x).ravel() for x in shapes(c)])
def encode(c,w):return b'TXF1'+struct.pack('>I',len(jd(c)))+jd(c)+N.asarray(w,dtype='<f4').tobytes()
def decode(b):
    assert b[:4]==b'TXF1'
    n=struct.unpack('>I',b[4:8])[0];c=json.loads(b[8:8+n]);w=N.frombuffer(b[8+n:],dtype='<f4').copy()
    assert len(w)==sum(math.prod(s[1:]) for s in shapes(c));return c,w
def adapt(data,cap):
    alpha=sorted(set(b''.join(data)));res=None
    for d in range(2,cap,2):
        c=spec(alpha,d);need=8+len(jd(c))+4*sum(math.prod(s[1:]) for s in shapes(c))
        if need>cap:break
        res=c
    if res is None:raise ValueError('no complete two-head model fits')
    return res
class Model:
    def __init__(self,c,A=N):
        self.c=c; self.A=A;self.tbl={x:i for i,x in enumerate(c['alphabet'])};self.tl={};self.pos={};self.cas={}
        j=0
        for t in shapes(c):
            sh=tuple(t[1:]);w=math.prod(sh);self.tl[len(self.tl)]=(j,j+w,sh);j+=w
    def canon(self,doc):
        unknown=len(self.tbl);return N.array([self.tbl.get(x,unknown) for x in doc],dtype=int)
    def forward(self,w,ids):
        a=self.A;c=self.c;d=c['d'];T=len(ids);H=c['heads'];V=c['v'];it=iter(self.tl.values())
        def take():
            i,j,sh=next(it);return a.reshape(w[i:j],sh)
        def lin(x):return a.dot(x,take())+take()
        def ln(x):
            xc=x-a.mean(x,axis=-1,keepdims=True);s=a.sqrt(a.mean(xc*xc,axis=-1,keepdims=True)+c['layernorm_epsilon'])
            return xc/s*take()+take()
        if T not in self.pos:
            f=N.arange(T)[:,None]*N.exp(-math.log(c['sinusoidal'])*N.arange(0,d,2)/d)
            p=N.empty((T,d));p[:,::2]=N.sin(f);p[:,1::2]=N.cos(f)
            self.pos[T]=p;self.cas[T]=N.triu(N.full((T,T),-N.inf),1)
        E=take();b0=take();h=d//H
        X=(d**.5)*E[ids]+self.pos[T]
        for j in range(c['blocks']):
            qkv=lin(ln(X));v3=a.transpose(a.reshape(qkv,(T,3,H,h)),(1,2,0,3));q,k,v=v3[0],v3[1],v3[2]
            weights=a.matmul(q,a.transpose(k,(0,2,1)))/h**.5+self.cas[T]; weights=a.exp(weights-a.max(weights,axis=-1,keepdims=True))
            ctx=a.matmul(weights/a.sum(weights,axis=-1,keepdims=True),v)
            X=X+lin(a.reshape(a.transpose(ctx,(1,0,2)),(T,d)))
            f=lin(ln(X));gel=.5*f*(1+a.tanh((2/math.pi)**.5*(f+.044715*f**3)));X=X+lin(gel)
        t=a.dot(ln(X),a.transpose(E[:V]))+b0;t=t-a.max(t,axis=1,keepdims=True)
        return t-a.log(a.sum(a.exp(t),axis=1,keepdims=True))
    def nl(self,w,doc):
        y=self.canon(doc);c=self.c;ids=N.r_[c['v'],y[:-1]];lp=self.forward(w,ids)[N.arange(len(y)),y]
        return -self.A.mean(lp)
    def lp(self,w,doc):
        y=self.canon(doc);c=self.c;o=self.forward(w,N.r_[c['v'],y[:-1]])[N.arange(len(y)),y]
        if len(self.tbl)<256:o=o-N.where(y==len(self.tbl),math.log(256-len(self.tbl)),0.)
        return o
def selfcheck():
    import autograd.numpy as A
    from autograd import value_and_grad
    rg=N.random.default_rng(783);C=spec([2,3,4],4);m=Model(C,A);w=init(C,rg);x=bytes([2,3,4,3]);f,g=value_and_grad(m.nl)(w,x);v=rg.normal(size=w.shape);v/=N.linalg.norm(v)
    # Relative central finite-difference scale from binary64 eps^(1/3).
    h=N.finfo(float).eps**(1/3)*(1+N.linalg.norm(w));fd=(m.nl(w+h*v,x)-m.nl(w-h*v,x))/(2*h);grad=float(N.dot(g,v))
    assert N.allclose(grad,fd,rtol=1e-5,atol=1e-8)
    lp=m.lp(w,x);assert N.allclose(lp[:2],m.lp(w,x[:2])) and N.allclose(lp[:2],m.lp(w,x[:2]+bytes([98,99]))[:2])
    v=N.exp([m.lp(w,b'\x02'+bytes([s]))[-1] for s in range(256)]);assert abs(v.sum()-1)<1e-10
    return dict(toy_directional_analytic=grad,toy_directional_fd=float(fd),byte_vector_sum=float(v.sum()))
def assess(c,w,qs):
    m=Model(c);D=[];n=nc=n4=nn=na=0;A=L=0.;P=V=0
    for q in qs:
        correct=0
        for e in q:
            summ=[]
            for t,ans in enumerate(e.aa):
                doc=e.p+ans;lp=m.lp(w,doc);s=float(N.sum(lp[len(e.p):]));summ.append(s)
                if ans==e.y:L-=float(N.sum(lp));A-=s;nn+=len(doc);na+=len(ans)
            target=e.aa.index(e.y);D.append(summ[target]-summ[1-target]);correct+=(e.aa[0] if summ[0]>summ[1] else e.aa[1] if summ[1]>summ[0] else min(e.aa))==e.y
            P+=math.exp(summ[target]);V+=sum(map(math.exp,summ));n+=1
        nc+=correct;n4+=correct==len(q)
    return dict(n=n,all4=n4,correct=nc,raw_bpb=L/nn/math.log(2),answer_bpb=A/na/math.log(2),mean_choice_bits=sum(max(0.,-d)+math.log1p(math.exp(-abs(d))) for d in D)/n/math.log(2),mean_signed_logit=math.fsum(D)/n,sampled_gold_probability=P/n,sampled_legal_probability=V/n)
def main(path,cap=16765):
    import autograd.numpy as A
    from autograd import value_and_grad
    import factorfit as z
    epoch=time.perf_counter();tic=time.process_time();t=time.perf_counter();san=selfcheck();checks=time.perf_counter()-t
    qs=z.groups('train',2,65536);ds=[e.raw for q in qs for e in q];seed=int.from_bytes(hashlib.sha256(b'snn-pretrain-standard-causal-reference-v1').digest()[:8],'big')
    cfg=adapt(ds,cap);rg=N.random.default_rng(seed);m=Model(cfg,A);w=init(cfg,rg);p=N.zeros_like(w);v=p.copy();grad=value_and_grad(m.nl)
    t=time.perf_counter();before=assess(cfg,w,qs);before_s=time.perf_counter()-t;ix=rg.permutation(len(ds));t=time.perf_counter()
    for i,j in enumerate(ix,1):
        loss,g=grad(w,ds[j]);p=.9*p+.1*g;v=.999*v+.001*g*g
        w-=.001*p/(1-.9**i)/(N.sqrt(v/(1-.999**i))+1e-8)
    fits=time.perf_counter()-t;buf=encode(cfg,w);assert len(buf)<=cap
    with open(path,'wb') as out:out.write(buf)
    t=time.perf_counter();C,W=decode(open(path,'rb').read());assert encode(C,W)==buf
    train=assess(C,W,qs);dev={}
    for n in (2,4):gs=z.groups('development',n,65536);dev[n]=assess(C,W,gs)
    print(json.dumps(dict(config=cfg,parameters=len(w),weight_dtype='fp32 on wire and read; some forward math promotes to fp64 via sinusoid tables; float64 training',checkpoint_bytes=len(buf),checkpoint_sha256=hashlib.sha256(buf).hexdigest(),cap_bytes=cap,train_seed=seed,training_examples=len(ds),training_bytes=sum(map(len,ds)),train_sha=z.digest(qs),correctness_checks=san,initial_training=before,frozen_training=train,used_development_only=dev,official_test_opened=False,factor_final_opened=False,time_s=dict(self_checks=checks,initial_evaluation=before_s,training= fits,frozen_train_dev_and_serialization=time.perf_counter()-t,all_wall=time.perf_counter()-epoch,all_cpu=time.process_time()-tic),process_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 16765)