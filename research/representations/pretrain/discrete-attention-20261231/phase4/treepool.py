"""Coarse/fine pooling of frozen causal distributions along an observed alphabet code tree.
Coordinates are branch selectors, trained from unannotated raw next tokens; see prereg.
Runtime dependencies NumPy, nnref.py and pstring.py; training driver uses factorfit.py.
No role labels, valid answer list, shape-specific split or static answer character rule in fit.
"""
import hashlib,heapq,itertools,json,math,struct,sys,time,resource
from collections import Counter
import numpy as np
import nnref as nn
import pstring as pp
import factorfit as z
def jd(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
class Pair:
    def __init__(self,pb,nb):
        cp=json.loads(pb);self.pb=pb;self.nb=nb;self.C,self.w=nn.decode(nb)
        self.nn=nn.Model(self.C);self.al=self.C['alphabet'];self.tab={x:i for i,x in enumerate(self.al)};self.K=self.C['v'];self.O=len(self.al);self.T={pp.unt(k):(den,dict(w)) for k,den,w in cp['rows']};self.B=z.WB(cp['b']);self.a=cp['k']/cp['d'];self.cache={}
        self.members=np.array([1.]*len(self.al)+([256-len(self.al)] if len(self.al)<256 else []));assert np.sum(self.members)==256
    def local(self,past):
        if past not in self.cache:
            r,n,_=self.B.rows[()];p=(np.array([r.get(b,0) for b in self.al]+([sum(v for k,v in r.items() if k not in self.tab)] if self.O<256 else []))+.5*self.members)/(n+128)
            for h in (past[1:],past):
                rec=self.B.rows.get(h)
                if rec:
                    r,n,u=rec;v=np.array([r.get(b,0) for b in self.al]+([sum(v for k,v in r.items() if k not in self.tab)] if self.O<256 else []));p=(v+u*p)/(n+u)
            self.cache[past]=p
        return self.cache[past]
    def laws(self,doc):
        if not doc:return np.empty((0,self.K)),np.empty((0,self.K)),np.array([],int)
        past=(256,256);P=[];Q=[];y=self.nn.canon(doc)
        for x,(key,ws,pref,_) in zip(doc,pp.scans(doc)):
            b=self.local(past);den,weights=self.T.get(key,(1,{}));v=np.zeros(self.K);m=0
            for i,c in weights.items():
                w=ws[i]
                if len(pref)<len(w) and w.startswith(pref):
                    j=self.tab.get(w[len(pref)],self.O);m+=c;v[j]+=c
            # Training/eval symbols always in TRAIN raw alphabet. For an externally supplied
            # new raw byte copied from history, returning a uniform OOV WITHIN bucket here is
            # a deliberate canonicalized version of the pointer law; see domain note in report.
            P.append((1-self.a*m/den)*b+self.a*v/den);past=past[1:]+(x,)
        q=self.nn.forward(self.w,np.r_[self.K,y[:-1]])
        return np.array(P),np.exp(q),y
def huffman(y,k):
    nodes=[(int(v),i,i) for i,v in enumerate(np.bincount(y,minlength=k))];heapq.heapify(nodes);pairs=[]
    while len(nodes)>1:
        a,i,l=heapq.heappop(nodes);b,j,r=heapq.heappop(nodes);pairs.append((l,r));heapq.heappush(nodes,(a+b,min(i,j),k+len(pairs)-1))
    return pairs
def masses(probs,tree):
    m=list(probs.T)
    for a,b in tree:m.append(m[a]+m[b])
    return m
def route_table(k,tree):
    # path[:,j] 0 below left child, 1 below right, -1 outside node.
    paths=[{i} for i in range(k)];tab=np.full((k,len(tree)),-1,dtype=int)
    for j,(a,b) in enumerate(tree):
        tab[list(paths[a]),j]=0;tab[list(paths[b]),j]=1;paths.append(paths[a]|paths[b])
    return tab
def terms(p,q,y,tree):
    k=p.shape[1];m=masses(p,tree);n=masses(q,tree);path=route_table(k,tree)
    # ln qbranch / pbranch for the actual next symbol, zero outside a node.
    D=np.zeros((len(y),len(tree)))
    for j,(a,b) in enumerate(tree):
        ds=path[y,j];i=k+j
        for sel,col in [(0,a),(1,b)]:
            focus=ds==sel
            D[focus,j]=np.log((n[col][focus]*m[i][focus])/(n[i][focus]*m[col][focus]))
    return D
def fit(p,q,y):
    tree=huffman(y,p.shape[1]);diff=terms(p,q,y,tree);sels=(diff.sum(axis=0)>0).astype(int).tolist()
    pi=p[np.arange(len(y)),y];qi=q[np.arange(len(y)),y];delta=qi-pi
    def deriv(a):return np.sum(delta/(pi+a*delta))
    if deriv(0)<=0:x=0.
    elif deriv(1)>=0:x=1.
    else:
        l,r=0.,1.
        while True:
            h=(l+r)/2
            if h==l or h==r:break
            if deriv(h)>0:l=h
            else:r=h
        x=(l+r)/2
    return dict(k=p.shape[1],tree=tree,selector=sels,mix=x,order=['Pword','TinyTransformer'])
def probs(meta,p,q):
    k=meta['k'];tree=meta['tree'];m=masses(p,tree);n=masses(q,tree);laws=[None]*(k+len(tree));laws[-1]=np.ones(len(p))
    for it in reversed(range(len(tree))):
        i=k+it;l,r=tree[it];src=n if meta['selector'][it] else m
        laws[l]=laws[i]*src[l]/src[i];laws[r]=laws[i]*src[r]/src[i]
    return np.stack(laws[:k],axis=1)
def pack(meta,pb,nb):
    hdr=jd(meta);return b'HUF1'+struct.pack('>III',len(hdr),len(pb),len(nb))+hdr+pb+nb
def unpack(w):
    assert w[:4]==b'HUF1';i,j,k=struct.unpack('>III',w[4:16]);assert len(w)==16+i+j+k
    return json.loads(w[16:16+i]),w[16+i:16+i+j],w[16+i+j:]
def next_distribution(compound,prefix):
    """Reference full-256-law replay from a complete wire checkpoint on any raw prefix.
    Unknown-symbol bucket uses a uniform conditional; this is declared normalization even
    when a component's out-of-training pointer would prefer a particular previous unknown.
    The zero byte is just a dummy position: neither frozen model reads its target to form
    the returned vector (Transformer input is shifted, pointer yields before consuming).
    For multiple calls, cache unpacked Pair in production instead of reloading each step.
    """
    meta,pb,nb=unpack(compound);pair=Pair(pb,nb);p,q,_=pair.laws(bytes(prefix)+bytes(1))
    V=probs(meta,p[-1:],q[-1:])[0]
    U=np.full(256,V[-1]/(256-len(pair.al))) if len(pair.al)<256 else np.empty(256)
    U[pair.al]=V[:len(pair.al)]
    return U
def evals(ex,rs,metrics):
    for name,L in rs.items():
        j=ex.aa.index(ex.y); logs=[v[len(ex.p):].sum() for v in L];ws=[math.exp(v) for v in logs];ds=float(logs[j]-logs[1-j]);c=metrics[name]
        c['full']-=float(L[j].sum());c['ans']-=logs[j];c['margin']+=ds;c['binary']+=max(0.,-ds)+math.log1p(math.exp(-abs(ds)));c['sample']+=ws[j];c['valid']+=sum(ws);pred=ex.aa[0] if ds*(1 if j==0 else -1)>0 else ex.aa[1] if ds*(1 if j==0 else -1)<0 else min(ex.aa)
        c['acc']+=int(pred==ex.y);c['qgood']+=int(pred==ex.y)
def assess(pair,meta,groups):
    names=['pool','optimized_linear','document_bayes_equal','Pword','TinyTransformer'];R={s:Counter() for s in names};count=bn=an=0
    for quart in groups:
        for s in R:R[s]['qgood']=0
        for e in quart:
            rs={s:[] for s in names}
            for candidate in e.aa:
                doc=e.p+candidate;p,q,y=pair.laws(doc);i=np.arange(len(y));py=p[i,y];qy=q[i,y];v=probs(meta,p,q)
                assert np.max(abs(v.sum(axis=1)-1))<1e-10
                if np.any(y==pair.O) and pair.O<256:raise ValueError('finite audit uses in-training byte alphabet, not OOV raw targets')
                l=np.log(py);r=np.log(qy);mix=meta['mix'];a=np.r_[0.,np.cumsum(l)];b=np.r_[0.,np.cumsum(r)]
                for s,lp in zip(names,[np.log(v[i,y]),np.log((1-mix)*py+mix*qy),np.diff(np.logaddexp(a,b)),l,r]):rs[s].append(lp)
            evals(e,rs,R);count+=1;bn+=len(e.raw);an+=len(e.y)
        for s in R:R[s]['all4']+=int(R[s]['qgood']==len(quart))
    return {s:dict(n=count,all4=v['all4'],correct=v['acc'],full_bpb=v['full']/bn/math.log(2),answer_bpb=v['ans']/an/math.log(2),choice_bits=v['binary']/count/math.log(2),mean_signed_logit=v['margin']/count,sampled_correct=v['sample']/count,sampled_legal=v['valid']/count) for s,v in R.items()}
def main(ppath,npath,opath):
    t=time.perf_counter();begin=t;pb=open(ppath,'rb').read();nb=open(npath,'rb').read();pair=Pair(pb,nb);group=z.groups('train',2,65536)
    seq=[pair.laws(e.raw) for Q in group for e in Q];p,q,y=[np.concatenate(a,axis=0) for a in zip(*seq)];tprep=time.perf_counter()-t;t=time.perf_counter()
    assert np.max(abs(p.sum(1)-1))<1e-10 and np.max(abs(q.sum(1)-1))<1e-10
    meta=fit(p,q,y);tt=time.perf_counter()-t;raw=pack(meta,pb,nb);open(opath,'wb').write(raw);M,pb1,nb1=unpack(open(opath,'rb').read());assert raw==pack(M,pb1,nb1)
    # Tied-node selector uses all occurrences. Single expert at every node reconstructs
    # that entire predictor, and training likelihood gains sum per node, not per example.
    for sel,ref in [(0,p),(1,q)]:
        one=dict(M,selector=[sel]*len(M['selector']));assert np.max(abs(probs(one,p[:50],q[:50])-ref[:50]))<1e-12
    v=probs(M,p,q);i=np.arange(len(y));fitgain=float(np.sum(np.log(v[i,y]/p[i,y])));summed=float(np.maximum(0,terms(p,q,y,M['tree']).sum(axis=0)).sum());assert abs(fitgain-summed)<1e-6
    pair=Pair(pb1,nb1);t=time.perf_counter();res={'train':assess(pair,M,group)}
    for k in [2,4]:res['used_dev'+str(k)]=assess(pair,M,z.groups('development',k,65536))
    print(json.dumps(dict(meta=M,train_bytes=len(y),input_reader_overhead_s=tprep,fit_tree_and_lambda_s=tt,frozen_scoring_s=time.perf_counter()-t,total_s=time.perf_counter()-begin,process_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wire_bytes=len(raw),learner_metadata_bytes=len(raw)-len(pb)-len(nb),sha256=hashlib.sha256(raw).hexdigest(),full_train_gain_vs_pword_nats=fitgain,node_additive_sum_nats=summed,results=res,official_test_opened=False,synthetic_final_opened=False),indent=2))
if __name__=='__main__':main(*sys.argv[1:])