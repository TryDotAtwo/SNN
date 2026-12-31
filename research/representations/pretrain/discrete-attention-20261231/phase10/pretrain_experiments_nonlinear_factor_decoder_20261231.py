"""Portable joint nonlinear SBF1 decoder; exact rational byte mass.
Requires independently audited decoder.py (SBN1/SBT1), no data side inputs.
"""
import sys,math,time,hashlib,json
from collections import Counter
from fractions import Fraction
from decoder import Decoder as BaseDecoder, Reader, unique
def step(h,m,a):
    if a==0:return h
    if a==1:return min(m,h+1)
    if a==2:return max(0,h-1)
    if a==3:return 0
    if a==4:return m
    if a==5:return m-h
    if a==6:return h//2
    raise ValueError('operator')
def parse_model(cp):
    if cp[:4]!=b'SBF1':
        return BaseDecoder(cp),[]
    r=Reader(cp)
    if r.take(4)!=b'SBF1':raise ValueError('magic')
    b=BaseDecoder(r.take(r.u(4)));n=r.u(2);features=[]
    if not n:raise ValueError('empty wrapper')
    for _ in range(n):
        mode=r.u(1);s=dict(mode=mode)
        if mode==0:
            width,bit,default=r.u(1),r.u(1),r.u(1)
            if not 1<=width<=8 or bit>=width or default>6:raise ValueError('invalid precision/operator')
            edits={}
            for _ in range(r.u(2)):
                x,op=r.u(1),r.u(1)
                if op>6 or op==default:raise ValueError('invalid override')
                unique(edits,x,op)
            table=[edits.get(x,default) for x in range(256)]
            s.update(width=width,bit=bit,default=default,edits=edits,table=table,maximum=(1<<width)-1)
        elif mode==1:pass
        elif mode in (2,3):
            d,x=r.u(1),r.u(1)
            if d not in range(1,6) or mode==2 and x>7:raise ValueError('lag/bit')
            s.update(lag=d,arg=x)
        else:raise ValueError('mode')
        rows={}
        for _ in range(r.u(4)):
            c,w=r.u(2),r.u(1)
            if c>=65535 or w not in (1,255):raise ValueError('row/sign')
            unique(rows,c,1 if w==1 else -1)
        if not rows:raise ValueError('empty feature')
        s['rows']=rows;features.append(s)
    r.done();return b,features
def odds(q,e):
    a,b=q,256-q
    if e>=0:a<<=e
    else:b<<=-e
    return a,b
class FactorDecoder:
    def __init__(self,cp):
        self.base,self.f=parse_model(cp);self.reset()
    def reset(self):
        self.base.reset();self.states=[0]*len(self.f)
    def active(self):
        for j,s in enumerate(self.f):
            mode=s['mode']
            if mode==0:on=(self.states[j]>>s['bit'])&1
            elif mode==1:on=True
            elif len(self.base.hist)>=s['lag']:
                x=self.base.hist[-s['lag']]
                on=(x>>s['arg'])&1 if mode==2 else x==s['arg']
            else:on=False
            if on:yield s['rows']
    def observe(self,x):
        for j,s in enumerate(self.f):
            if s['mode']==0:self.states[j]=step(self.states[j],s['maximum'],s['table'][x])
        self.base.observe(x)
    def branches(self):
        q=self.base.quants();active=list(self.active());offset=self.base.prev*255
        def f(node):
            c=offset+node-1;e=sum(r.get(c,0) for r in active);return odds(q(node),e)
        return f
    def mass(self,x):
        p=Fraction(1);node=1;br=self.branches()
        for k in range(7,-1,-1):
            y=(x>>k)&1;a,b=br(node);p*=Fraction(a if y else b,a+b);node=node*2+y
        return p
    def distribution(self):
        br=self.branches();layer=[Fraction(1)]
        for k in range(8):
            node=1<<k;out=[]
            for p in layer:
                a,b=br(node);out.extend([p*Fraction(b,a+b),p*Fraction(a,a+b)]);node+=1
            layer=out
        assert sum(layer)==1 and all(m>0 for m in layer)
        return layer
    def greedy(self):return max(enumerate(self.distribution()),key=lambda z:(z[1],-z[0]))[0]
def comp(F,G):return tuple(F[x] for x in G)
class Sync:
    """Chronological function composition; minimal suffix that maps all states identically."""
    def __init__(self,feature):
        self.I=tuple(range(feature['maximum']+1));self.front=[];self.back=[]
        self.maps=[tuple(step(h,feature['maximum'],a) for h in self.I) for a in range(7)]
        self.table=feature['table']
    def __len__(self):return len(self.front)+len(self.back)
    def add(self,x):
        F=self.maps[self.table[x]]
        self.back.append((F,comp(F,self.back[-1][1] if self.back else self.I)))
    def product(self):
        return comp(self.back[-1][1] if self.back else self.I,self.front[-1][1] if self.front else self.I)
    def const(self):
        # Every primitive is monotone or antitone, so composition constant iff endpoints agree.
        B=self.back[-1][1] if self.back else self.I;F=self.front[-1][1] if self.front else self.I
        return B[F[0]]==B[F[-1]]
    def pop(self):
        if not self.front:
            while self.back:
                F,_=self.back.pop();self.front.append((F,comp(self.front[-1][1] if self.front else self.I,F)))
        return self.front.pop()
    def forget(self):
        if not self.const():return None
        while len(self):
            x=self.pop()
            if not self.const():self.front.append(x);return len(self)
        raise AssertionError('nontrivial state identity')
def score(cp,raw,verify=True,audit_memory=False):
    t=time.perf_counter();d=FactorDecoder(cp);nll=0;checked=0;loss_by_lf=[0.,0.,0.];count_by_lf=[0,0,0]
    fids=[(j,s) for j,s in enumerate(d.f) if s['mode']==0]
    hist=[Counter() for _ in fids];unforgot=[0 for _ in fids];maxstates=[set() for _ in fids]
    for i,x in enumerate(raw):
        if i%4096==0:
            d.reset()
            sc=[Sync(s) for j,s in fids] if audit_memory else []
        if verify and i<64:
            p=d.distribution();assert p[x]==d.mass(x);checked+=256
        m=d.mass(x);l=math.log2(m.denominator)-math.log2(m.numerator);nll+=l;lf=1 if x==10 else 2 if x==13 else 0;loss_by_lf[lf]+=l;count_by_lf[lf]+=1
        if audit_memory:
            for z,(j,s) in enumerate(fids):
                h=d.states[j];maxstates[z].add(h);horizon=sc[z].forget()
                if horizon is None:unforgot[z]+=1
                else:hist[z][horizon]+=1
                sc[z].add(x)
        d.observe(x)
    meta=[]
    for j,s in enumerate(d.f):
        a=dict(s);a.pop('rows');a.pop('table',None);a['row_count']=len(s['rows']);meta.append(a)
    return dict(bytes=len(cp),sha256=hashlib.sha256(cp).hexdigest(),nll_bits=nll,bpb=nll/len(raw),
                checked_mass_cells=checked,wall_sec=time.perf_counter()-t,features=meta, target_linebreak_partition={'counts_other_lf_cr':count_by_lf,'loss_bits_other_lf_cr':loss_by_lf},
                synchronization=[dict(feature_index=j,histogram=dict(sorted(hist[z].items())),unsynchronized=unforgot[z],visited_states=len(maxstates[z])) for z,(j,s) in enumerate(fids)] if audit_memory else [])
if __name__=='__main__':
    raw=open(sys.argv[1],'rb').read()
    for pp in sys.argv[2:]:
        cp=open(pp,'rb').read()
        print(json.dumps({'path':pp,**score(cp,raw,audit_memory=cp[:4]==b'SBF1')}),flush=True)
