"""Learn proper conditional terminal byte law alongside a frozen raw open-name word law.
No manual stop token, answer locations or speaker/record labels. Every observed delimiter
updates the same learner. Config references immutable word checkpoint and shared B counts.
"""
from collections import defaultdict
import math
import raw_orbit_pointer as ori

def key(h,w,k,kind):
    if k==0:return ''
    z=ori.shape(h,k,kind)
    if kind=='pattern':
        age=next((i for i,(v,_) in enumerate(reversed(h[-k:]),1) if v==w),0)
        return z+'|'+str(age)
    return z

def localbits(k,z,ts,kind,markers):
    # Independent self-delimiting row inside fixed shared ABI. Reference count, D and alphabet shared.
    q=len(markers);b=(q-1).bit_length();aa=z.split('|');s=list(map(int,aa[0].split(','))) if aa[0] else []
    return ori.gamma(k+1)+k*b+(sum(ori.gamma(i+1) for i in s[::2])+ (ori.gamma(int(aa[1])+1) if len(aa)>1 else 0) if kind=='pattern' else 0)+ori.gamma(len(ts)+1)+sum(b+ori.gamma(n) for d,n in ts.items())

def train(docs,word,base):
    mark=word['markers'];D=word['D'];bg=ori.Background(base,word['order'],mark);raw=[];rr=[]
    for h,c,w,m,prob in ori.makeevents(docs,bg):
        if m is None:continue   # Censored final prefixes give constant 1 for marker channel, not a missing label in loss.
        cur=c
        for x in w:cur=bg.nxt(cur,x)
        p=bg.dist(cur);p0=p[m]/math.fsum(p[d] for d in mark)
        raw.append((h,w,m,p0));rr.append(p0)
    out={};st=[]
    for k in range(1+max((len(h) for h,w,m,b in raw),default=0)):
        groups=defaultdict(list)
        for i,(h,w,m,b) in enumerate(raw):
            if len(h)>=k:groups[key(h,w,k,word['kind'])].append(i)
        rows={};gain=0.;bits=0
        for z,ls in groups.items():
            a,ts=ori.allocate([(rr[i],{raw[i][2]:1.}) for i in ls],D)
            if not ts:continue
            new=[(a*rr[i]+ts.get(raw[i][2],0))/D for i in ls]
            g=math.fsum(math.log(v/rr[i]) for i,v in zip(ls,new));b=localbits(k,z,ts,word['kind'],mark)
            if g<=b*math.log(2):continue
            rows[z]={str(d):n for d,n in ts.items()};gain+=g;bits+=b
            for i,v in zip(ls,new):rr[i]=v
        if rows:out[str(k)]=rows
        st.append([k,len(groups),len(rows),gain,bits])
    return {'abi':'marked-orbit-terminal-v1','kind':word['kind'],'rows':out},{'observed_markers':len(raw),'estimated_row_bits':sum(x[4] for x in st),'accepted_rows':sum(x[2] for x in st),'gain_nats':math.fsum(math.log(x/p0) for x,(_,_,_,p0) in zip(rr,raw)),'stages':st}

class Scorer:
    def __init__(self,word,base,marks):
        self.word=ori.Scorer(word,base);self.marks=marks;self.ks=sorted(map(int,marks['rows']))
        if word['kind']!=marks['kind']:raise ValueError('incompatible causal feature ABI')
    def prefix(self,s):return self.word.prefix(s)
    def advance(self,s,x):return self.word.advance(s,x)
    def law(self,h,w,cur):
        p=self.word.bg.dist(cur);ms=self.word.bg.markers;tot=math.fsum(p[d] for d in ms)
        r={d:p[d]/tot for d in ms};D=self.word.cp['D']
        for k in self.ks:
            if k>len(h):break
            row=self.marks['rows'][str(k)].get(key(h,w,k,self.marks['kind']))
            if not row:continue
            rest=D-sum(row.values());r={d:(rest*v+row.get(str(d),0))/D for d,v in r.items()}
        return r
    def distribution(self,s):
        p=self.word.distribution(s);h,c,cur,w=s;tau=math.fsum(p[d] for d in self.word.bg.markers)
        r=self.law(h,w,cur)
        for d,v in r.items():p[d]=tau*v
        return p
    def continuation(self,state,continuation):
        p=self.word.continuation(state,continuation);s=state
        for x in continuation:
            if x in self.word.bg.set:
                h,c,cur,w=s;prior=self.word.bg.dist(cur);b=prior[x]/math.fsum(prior[d] for d in self.word.bg.markers)
                p+=math.log(self.law(h,w,cur)[x]/b)
            s=self.advance(s,x)
        return p
