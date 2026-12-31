"""Address-scoped latent native reads, with a single shared causal byte base.
The two reusable low-bit operators are supplied by a previous raw-pretraining stage.
Score and deployment keep all supported assignments; no gold masks or observations of future records.
"""
import math,itertools,collections,time
from raw_mixture_grammar import unpackprogram
from record_fold import rows,trace_bg
from record_fold_deploy import ladd
def lse(xs):
    v=-math.inf
    for x in xs:v=ladd(v,x)
    return v
def merge(D,k,v):D[k]=ladd(D.get(k,-math.inf),v)
def find(W,k):
    for name,bit in W:
        if name==k:return bit
    return None
def put(W,k,b):return tuple(sorted(W+((k,b),)))
class Kernel:
 def __init__(self,programs,scope,tick):
    # Portable prior and scopes have one byte each; graph maps independent of latent settings.
    cfg=[unpackprogram(w) for w in programs];s,g,pol=cfg[0];o,i,a,ki,v,f=s
    if len(cfg)!=2 or scope not in ('global','operand','accumulator','iid') or tick not in (1,2,3):raise ValueError('ABI')
    if any(s2[:3]!=(o,i,a) or len(s2[3])!=len(ki) or s2[-1][:3]!=f[:3] or g2!=g for s2,g2,p2 in cfg):raise ValueError('incompatible learned input/address interface')
    if len(ki)<2:raise ValueError('fold needs open operands')
    self.ops=cfg;self.o=o;self.i=i;self.a=a;self.k=len(ki);self.g=g;self.fold=f[:3]
    self.mem=[{},{}];self.scope=scope;self.lpi=[math.log(tick/4),math.log1p(-tick/4)]
    self.active={((),None):0.};self.rate=0.;self.lB=0.;self.lZ=0.;self.buf=bytearray()
    self.max_states=1;self.lookups=0;self.max_bits=0;self.max_active=0;self.peak_map_slots=1;self.boundary_peak=1
 def lp_match(self,answer,logB,match):
    if answer is None:return 0.
    lb=math.log1p(-self.rate)
    return ladd(lb,math.log(self.rate)-logB) if match else lb
 def posterior(self,raw,logB):
    D={}
    for (W,y),w in self.active.items():
        match=y is not None and y.startswith(raw);v=w+self.lp_match(y,logB,match)
        merge(D,W,v)
    z=lse(D.values());self.peak_map_slots=max(self.peak_map_slots,len(self.active)+2*len(D));return z,{W:w-z for W,w in D.items()}
 def branch(self,W,x,args):
    # Programs share the observable arity but may use different slots for the accumulator.
    val=[]
    for d,(s,g,p) in enumerate(self.ops):
        acc=s[-1][-1];key=args[:acc]+(x,)+args[acc:];val.append(self.mem[d].get(key));self.lookups+=1
    if val[0]==val[1]:
        yield W,val[0],0.;return
    if self.scope=='iid':
        for b,y in enumerate(val):yield W,y,self.lpi[b]
        return
    key=b'' if self.scope=='global' else (tuple(args) if self.scope=='operand' else x)
    b=find(W,key)
    if b is not None:yield W,val[b],0.;return
    for b,y in enumerate(val):yield put(W,key,b),y,self.lpi[b]
 def advance_record(self,raw,post):
    assert raw[-1]==self.o
    r=tuple(x for x in raw[:-1].split(bytes([self.i])) if x);a=self.a;K=self.k
    def write(which):
        for u,(s,g,p) in enumerate(self.ops):
            if bool(p&1)!=which or len(r)!=a:continue
            key=tuple(r[q] for q in s[3]);v=r[s[4]]
            if p&2:self.mem[u].setdefault(key,v)
            else:self.mem[u][key]=v
    write(False);left,right,rev=self.fold;seq=r[left:len(r)-right if right else len(r)];seq=seq[::-1] if rev else seq
    self.rate=self.g[int(len(r)==a)]/4
    if not self.rate or not seq or (len(seq)-1)%(K-1):
        A={(W,None):w for W,w in post.items()}
    else:
        st={(W,seq[0]):w for W,w in post.items()}
        for i in range(1,len(seq),K-1):
            nxt={};args=tuple(seq[i:i+K-1])
            for (W,x),w in st.items():
                if x is None:merge(nxt,(W,None),w);continue
                for ww,y,mu in self.branch(W,x,args):merge(nxt,(ww,y),w+mu)
            self.max_states=max(self.max_states,len(st),len(nxt));self.peak_map_slots=max(self.peak_map_slots,len(self.active)+len(post)+len(st)+len(nxt));st=nxt
        A={(W,None if x is None else x+bytes([self.o])):w for (W,x),w in st.items()}
    self.peak_map_slots=max(self.peak_map_slots,len(self.active)+len(post)+len(A)+(len(st) if self.rate and seq and (len(seq)-1)%(K-1)==0 else 0));self.boundary_peak=max(self.boundary_peak,len(A));self.active=A;write(True)
    self.max_states=max(self.max_states,len(A));self.max_bits=max(self.max_bits,max(map(lambda u:len(u[0]),A)))
    self.max_active=max(self.max_active,sum(y is not None for W,y in A))
 def vector(self,base):
    # Common-base coefficient + sparse surviving forced bytes at this exact observed prefix.
    raw=bytes(self.buf);lb=[];atoms={}
    for (W,y),w in self.active.items():
        lb.append(w+(0 if y is None else math.log1p(-self.rate)))
        if y is not None and y.startswith(raw):merge(atoms,y[len(raw)],w+math.log(self.rate)-self.lB)
    b=math.exp(lse(lb)-self.lZ);a={x:math.exp(z-self.lZ) for x,z in atoms.items()}
    return [b*p+a.get(x,0.) for x,p in enumerate(base)]
 def observe(self,x,lp):
    self.buf.append(x);self.lB+=lp;raw=bytes(self.buf);old=self.lZ
    self.lZ,post=self.posterior(raw,self.lB);v=lp+self.lZ-old
    if x==self.o:
        self.advance_record(raw,post);self.buf.clear();self.lB=0.;self.lZ=0.
    return v
def train_trace(bg,d,o,i):
    l=trace_bg(bg,d);rr=rows(d,o,i);off=0;out=[]
    for e,s,c in rr:
        ll=math.fsum(l[off:off+len(s)]);off+=len(s);out.append((s,c,ll))
    return out
def score(programs,scope,tick,trace):
    k=Kernel(programs,scope,tick);gain=0.
    for raw,c,lp in trace:
        z,p=k.posterior(raw,lp);gain+=z
        if c:k.advance_record(raw,p)
    return gain,(k.max_states,k.max_bits,k.lookups,k.max_active)
def fit(docs,bg,programs):
    o,i=unpackprogram(programs[0])[0][:2];trace=[train_trace(bg,d,o,i) for d in docs];out={}
    for scope in ['global','iid','operand','accumulator']:
        for t in (1,2,3):
            v=0.;peak=bits=work=0;t0=time.perf_counter()
            for d in trace:
                s,(z,b,c,_)=score(programs,scope,t,d);v+=s;peak=max(peak,z);bits=max(bits,b);work+=c
            out[scope+'/'+str(t)]=dict(train_gain=v,max_live_assignments=peak,max_bound_keys=bits,lookup_ops=work,seconds=time.perf_counter()-t0)
    return out
