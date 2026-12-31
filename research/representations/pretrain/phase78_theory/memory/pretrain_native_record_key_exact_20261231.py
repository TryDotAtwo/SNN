"""Outward dyadic certification for original WB4 + h0/h1 field cache +
per-document posterior mixture odds, and exact finite native gate ranking.
No materialization of enormous exact posterior rational by default; interval
comparison is sound, unresolved remains unknown if precision not admitted.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
import math

def cmp(a,b):
    m,e=a;n,f=b
    if not m or not n:return (m>n)-(m<n)
    A=m.bit_length()+e;B=n.bit_length()+f
    if A!=B:return (A>B)-(A<B)
    if e<f:return -cmp(b,a)
    if e==f:return (m>n)-(m<n)
    d=e-f;q=n>>d
    if m!=q:return (m>q)-(m<q)
    return -int((n&-n).bit_length()-1<d)

def norm(n,e,p,up):
    if not n:return 0,0
    s=max(0,n.bit_length()-p)
    if s:
        m=n>>s
        if up and (n&-n).bit_length()-1<s:m+=1
    else:m=n
    if m.bit_length()>p:assert m==1<<p;m>>=1;s+=1
    q=p-m.bit_length()
    return m<<q,e+s-q

def ratio(n,d,p,up):
    if n==0:return 0,0
    if n<0 or d<=0:raise ValueError('positive rational')
    e=n.bit_length()-d.bit_length()
    if e>=0:
        if n<d<<e:e-=1
    else:
        if n<<(-e)<d:e-=1
    s=p-1-e
    a,b=(n<<s,d) if s>=0 else (n,d<<(-s))
    q,r=divmod(a,b)
    if up and r:q+=1
    return norm(q,-s,p,up)

def m_mul(a,b,p,up):
    return norm(a[0]*b[0],a[1]+b[1],p,up)
def m_div(a,b,p,up):
    if not b[0]:raise ValueError('zero denominator')
    if not a[0]:return 0,0
    q,e=ratio(a[0],b[0],p,up);return q,e+a[1]-b[1]
def m_add(a,b,p,up):
    if not a[0]:return b
    if not b[0]:return a
    if a[1]<b[1]:a,b=b,a
    m,e=a;n,f=b;s=e-f
    if s>=p:
        # n<2^p, so smaller addend is strictly below one unit of a.
        return norm(m+int(up),e,p,up)
    return norm((m<<s)+n,f,p,up)

class Arithmetic:
    def __init__(self,p):
        if p<3:raise ValueError('precision')
        self.p=p;self.cached={};self.zero=((0,0),(0,0));self.one=(norm(1,0,p,False),norm(1,0,p,True))
    def point(self,x):
        if isinstance(x,int):x=F(x)
        if not isinstance(x,F) or x<0:raise ValueError('rational')
        if x not in self.cached:
            a,b=x.numerator,x.denominator;self.cached[x]=(ratio(a,b,self.p,False),ratio(a,b,self.p,True))
        return self.cached[x]
    def add(self,a,b):
        return (m_add(a[0],b[0],self.p,False),m_add(a[1],b[1],self.p,True))
    def mul(self,a,b):
        return (m_mul(a[0],b[0],self.p,False),m_mul(a[1],b[1],self.p,True))
    def div(self,a,b):
        return (m_div(a[0],b[1],self.p,False),m_div(a[1],b[0],self.p,True))
    def power(self,a,n):
        o=self.one
        while n:
            if n&1:o=self.mul(o,a)
            n>>=1
            if n:a=self.mul(a,a)
        return o
    def compare(self,a,b):
        if cmp(a[0],b[1])>0:return 1
        if cmp(a[1],b[0])<0:return -1
        if cmp(a[0],a[1])==0 and cmp(b[0],b[1])==0:return cmp(a[0],b[0])
        return None
    def shift(self,a,e):
        return tuple((m,f+e) if m else (0,0) for m,f in a)
    def log(self,a):
        return tuple(math.log(m)+e*math.log(2) if m else -math.inf for m,e in a)

def wb_exact(bg,d,t):
    y=d[t];n,u,nd,r=bg.wb.data[b''];a=sum(r.get(j,0) for j in bg.S)
    p=F(2*r.get(y,0)+1,2*(n+128));s=F(2*a+len(bg.S),2*(n+128))
    for k in range(1,1+min(bg.wb.order,t)):
        z=bg.wb.data.get(d[t-k:t])
        if z:
            n,u,nd,r=z;a=sum(r.get(j,0) for j in bg.S);p=(r.get(y,0)+u*p)/(n+u);s=(a+u*s)/(n+u)
    return p,s

def layer(A,h,total,c,U):
    if not total:return h
    return A.div(A.add(A.point(c),A.mul(A.point(U),h)),A.point(total+U))

def events(bg,d,A):
    """Exact semantics of BG.events, with outward interval field-event mass.
    Per-doc static equal-prior mixture of raw WB field law and two historical
    complete-field WB layers; posterior odds updated from all observed
    fields using base law only, independent of installed native head.
    """
    pos=defaultdict(Counter);typed=defaultdict(Counter);pn=Counter();tn=Counter()
    prefix=[];start=0;L=A.one;O=A.one
    def finish(y,closed,histmass):
        j=len(prefix);k=bg.typ(prefix[0]) if j else 2;ctx=k,j
        c0=pos[j][y] if closed else sum(v for w,v in pos[j].items() if w.startswith(y))
        c1=typed[ctx][y] if closed else sum(v for w,v in typed[ctx].items() if w.startswith(y))
        h=layer(A,histmass,pn[j],c0,len(pos[j]));h=layer(A,h,tn[ctx],c1,len(typed[ctx]))
        a=A.div(A.add(histmass,A.mul(O,h)),A.add(A.one,O))
        return ctx,h,a
    for t,x in enumerate(d):
        p,s=wb_exact(bg,d,t)
        if x not in bg.S:
            L=A.mul(L,A.point(p));continue
        y=d[start:t];l=A.mul(L,A.point(s));ctx,h,a=finish(y,True,l)
        yield start,t+1,ctx,tuple(prefix),y,True,a
        O=A.mul(O,A.div(h,l));j=ctx[1]
        pos[j][y]+=1;typed[ctx][y]+=1;pn[j]+=1;tn[ctx]+=1
        if x==10:prefix=[]
        else:prefix.append(y)
        start=t+1;L=A.one
    if start<len(d):
        y=d[start:];ctx,h,a=finish(y,False,L)
        yield start,len(d),ctx,tuple(prefix),y,False,a

def initial_precision(total):
    # Conservative starting width from O(total^2) relative-error accumulation
    # in field mixture odds and score product; strict comparisons still use
    # actual outward endpoints, never assume resolution from this width.
    return (512*256*(total+1)**2).bit_length()+1

class Score:
    def __init__(self,A,masses):
        self.A=A;self.masses=tuple(masses);self.factors={};self.scores={};self.comparisons=0
    def hit(self,i,j):
        k=i,j
        if k not in self.factors:
            A=self.A;a=self.masses[i]
            self.factors[k]=A.div(A.add(A.mul(A.point(F(256-j,256)),a),A.point(F(j,256))),a)
        return self.factors[k]
    def raw(self,H,miss,j):
        if not j:return self.A.one
        k=H,miss,j
        if k not in self.scores:
            A=self.A;z=A.power(A.point(F(256-j,256)),miss);h=H
            while h:
                b=h&-h;h-=b;z=A.mul(z,self.hit(b.bit_length()-1,j))
            self.scores[k]=z
        return self.scores[k]
    def compare(self,A,B):
        # Each (hit mask, misses, gate tickets, full incremental row byte cost)
        h,m,j,c=A;H,M,J,C=B;R=self.A
        self.comparisons+=1
        if (h,m,j,c)==(H,M,J,C):return 0
        return R.compare(R.shift(self.raw(h,m,j),-8*c),R.shift(self.raw(H,M,J),-8*C))
    def gate(self,H,miss):
        if not H:return 0,True
        if not miss:return 255,True # hits monotone, always a max; actual base<1
        l=0;r=255
        while l<r:
            j=(l+r)//2;v=self.compare((H,miss,j+1,0),(H,miss,j,0))
            if v is None:return j,False
            if v>0:l=j+1
            else:r=j
        return l,True
