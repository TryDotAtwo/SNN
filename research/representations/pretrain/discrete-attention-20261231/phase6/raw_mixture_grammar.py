"""Low-bit document mixture of recurrent raw-record programs with causal posterior routing.
Structural candidates inherit the record-fold language. Includes pre- vs post-commit read
and first-vs-latest record update, learned unfettered by task tags. Each recurrent program
runs whether or not the document mixture currently favors it. Fixed pointwise training
search is not a universal or global structural optimum.
"""
import collections,itertools,math,json,struct,time,base64,gzip,numpy as np
from record_fold import bgtrain,bgp,trace_bg,rows,folds,read,encode
from record_fold_deploy import Decoder as RawFold,ladd

def wire(spec,gate,policy):
    return encode(spec,gate)+bytes([policy])
def unpackprogram(w):
    o,i,a,k=w[1:5];ki=tuple(w[5:5+k]);v,l,r,rev,acc,g0,g1,policy=w[5+k:]
    return (o,i,a,ki,v,(l,r,rev,acc)),(g0,g1),policy
class Program(RawFold):
    def __init__(self,bg,prog):
        super().__init__(bg,None);self.spec=None;self.policy=0
        if prog:
            self.spec,self.g,self.policy=unpackprogram(prog)
    def observe(self,b):
        p=self.logp(b);target=self.target
        if target is not None and b==target[self.offset]:
            self.lc-=p;self.lb+=math.log(bgp(self.bg,self.hist,b))-p;self.offset+=1
            if self.offset==len(target):self.reset()
        else:self.reset()
        self.hist=(self.hist+[b])[-2:]
        if self.spec:
            o,i,a,ki,v,f=self.spec
            if b!=o:self.row.append(b);return p
            r=tuple(x for x in bytes(self.row).split(bytes([i])) if x);self.row.clear()
            def update():
                if len(r)==a:
                    key=tuple(r[j] for j in ki)
                    if self.policy&2:self.mem.setdefault(key,r[v])
                    else:self.mem[key]=r[v]
            if not self.policy&1:update()
            x,d=read(self.mem,r,f,len(ki));self.read_depth=d
            if self.policy&1:update()
            j=self.g[int(len(r)==a)]
            if x is not None and j:
                self.target=x+bytes([o]);self.offset=0;self.lc=math.log(j/4);self.lb=math.log1p(-j/4);self.probes+=1
            else:self.reset()
        return p

def calcprofile(RD,spec,policy):
    o,i,a,ki,v,f=spec;n=len(RD)
    # real log-likelihood ratio for each of two causal gates and each nonzero grid rate
    A=np.zeros((2,4,n),np.float64);ob=bytes([o]);lf=[0]+[math.log1p(-j/4) for j in range(1,4)]
    for ix,(rs,lp) in enumerate(RD):
        mem={}
        for t in range(len(rs)-1):
            r,_,closed=rs[t]
            if not closed:break
            key=tuple(r[j] for j in ki) if len(r)==a else None;w=(key is not None and (not policy&2 or key not in mem))
            if w and not policy&1:mem[key]=r[v]
            x,_=read(mem,r,f,len(ki))
            if w and policy&1:mem[key]=r[v]
            if x is None:continue
            out=x+ob;tar,complete=rs[t+1][1:]
            hit=(tar==out if complete else out.startswith(tar));group=int(key is not None)
            for j in range(1,4):
                A[group,j,ix]+=ladd(lf[j],math.log(j/4)-lp[t+1]) if hit else lf[j]
    return A

def compile_library(docs,seps):
    bg=bgtrain(docs);ls=[trace_bg(bg,d) for d in docs];library=[(b'',np.zeros(len(docs)))];seen={library[0][1].tobytes():0}
    analyzed=0;nprog=0
    for o,i in itertools.permutations(seps,2):
        RD=[]
        for d,l in zip(docs,ls):
            rr=rows(d,o,i);start=0;lp=[]
            for r,s,c in rr:lp.append(math.fsum(l[start:start+len(s)]));start+=len(s)
            RD.append((rr,lp))
        ar=sorted({len(r) for rr,_ in RD for r,s,c in rr if c and 2<=len(r)<=255})
        for a in ar:
            for k in range(1,a):
                for fields in itertools.permutations(range(a),k+1):
                    for f in folds(max(ar),k):
                        spec=(o,i,a,fields[:-1],fields[-1],f)
                        for policy in range(4):
                            A=calcprofile(RD,spec,policy);nprog+=1
                            for g in itertools.product(range(4),repeat=2):
                                if not any(g):continue
                                val=A[0,g[0]]+A[1,g[1]];buf=wire(spec,g,policy);analyzed+=1
                                # Match ONLY this acquired vector; preserve earliest canonical low-bit
                                # wire for ties. Different equal-train programs needn't equal on new data.
                                key=val.tobytes()
                                if key not in seen:seen[key]=len(library);library.append((buf,val))
                                elif (len(buf),buf)<(len(library[seen[key]][0]),library[seen[key]][0]):library[seen[key]]=(buf,val)
    return bg,library,dict(recurrent_schemas=nprog,grid_programs=analyzed,unique_train_columns=len(library))

def modelcode(weights,lib):
    parts=[(int(k),lib[j][0]) for j,k in weights.items() if k and j!=0]
    if not parts:return b''
    return bytes([1,len(parts)])+b''.join(bytes([k,len(w)])+w for k,w in sorted(parts,key=lambda a:a[1]))
def mixture_gain(w,lib,D):
    acc=None
    for j,ticks in w.items():
        if not ticks:continue
        x=lib[j][1]+math.log(ticks/D)
        acc=x.copy() if acc is None else np.logaddexp(acc,x)
    return float(acc.sum())
def select(lib,D=4):
    # All stand-alone experts or BG; true likelihood coordinate birth/exchange on a shared
    # finite simplex incl simultaneous insertion of a WHOLE recurrent predictor and prior.
    single=max(range(len(lib)),key=lambda j:mixture_gain({j:D},lib,D)-len(modelcode({j:D},lib))*8*math.log(2))
    w={single:D};score=mixture_gain(w,lib,D)-len(modelcode(w,lib))*8*math.log(2)
    history=[score];offers=0
    while True:
        best=score;ww=w
        for old,num in w.items():
            for n in range(1,num+1):
                for new in range(len(lib)):
                    if new==old:continue
                    v=dict(w);v[old]-=n
                    if not v[old]:del v[old]
                    v[new]=v.get(new,0)+n;g=mixture_gain(v,lib,D)-len(modelcode(v,lib))*8*math.log(2);offers+=1
                    if g>best:best=g;ww=v
        if ww is w:break
        w=ww;score=best;history.append(best)
    return w,single,dict(net_history=history,offers=offers,model_bytes=len(modelcode(w,lib)))

class Mixed:
    def __init__(self,bg,components,reset_outer=None):
        # components list [(integer prior ticks, byte-encoded program)], permits bg program b''.
        D=sum(k for k,w in components);self.experts=[Program(bg,w) for k,w in components]
        self.prior=[math.log(k/D) for k,w in components];self.logw=self.prior.copy();self.reset_outer=reset_outer
    def logp(self,x):
        return float(np.logaddexp.reduce([w+d.logp(x) for w,d in zip(self.logw,self.experts)]))
    def vec(self):
        ps=[d.vec() for d in self.experts];return [math.fsum(math.exp(w)*p[x] for w,p in zip(self.logw,ps)) for x in range(256)]
    def observe(self,x):
        l=[w+d.observe(x) for w,d in zip(self.logw,self.experts)];tot=float(np.logaddexp.reduce(l))
        self.logw=[v-tot for v in l] if x!=self.reset_outer else self.prior.copy()
        return tot
