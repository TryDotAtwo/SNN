"""Fresh per-symbol convex mixture of two exact causal observers.
Both advance on actual raw byte/STOP regardless selected branch.
Same old PPM byte state shared, no field posterior gate. JML1 proper
free field law; no target length or answer supplied. Source-only.
"""
from fractions import Fraction as F
from causal_native_package import u,blob,Reader as Code,finish
from role_capture_online import RoleReader,STOP,END
from jmr_online import PPMConfig,qbytes

def local_wire(ppcp,gcp,rate):
    if type(rate)is not int and not isinstance(rate,F):raise ValueError('actual exact rational local rate')
    p=F(rate)
    if not 0<=p<=1:raise ValueError('actual convex mixture rate')
    PPMConfig.read(ppcp)
    from role_capture_ppm import Adaptive
    A=Adaptive.read(gcp)
    if not p:return ppcp # exact all-history pure base
    if p==1:return b'JMR1'+blob(ppcp)+blob(A.initial_wire())+u(1)+u(1) # grammar-only same law
    return b'JML1'+blob(ppcp)+blob(A.initial_wire())+u(p.numerator)+u(p.denominator)

class LocalReader:
    """Exact input-only local mixture reader using actual RoleReader
    grammar-only observer and the SAME retained PPM state. STOP
    hazard >=(1-rate)*old geometric hazard >0 throughout field,
    hence a.s. finite field termination. Explicit atomic update/
    resource refusal through owner reader.
    """
    def __init__(self,cp,L,committed=None,ppm=None,fields=0,external=0):
        self.cp=bytes(cp);R=Code(self.cp)
        if R.raw(4)!=b'JML1':raise ValueError('actual active local role mixture CP')
        p=R.blob();g=R.blob();self.rate=F(R.uint(),R.uint())
        if not 0<self.rate<1:raise ValueError('actual strict local mixture gate')
        finish(R,local_wire(p,g,self.rate));self.L=L
        # Synthetic grammar-only wrapper is execution representation,
        # not a second paid checkpoint. Actual both bytes resident.
        self.R=RoleReader(local_wire(p,g,F(1)),L,external=len(self.cp)+external,committed=committed,ppm=ppm,fields=fields)
    @property
    def phase(self):return self.R.phase
    def hazard(self):
        a,b=self.R.PC.length[self.R.phase];return F(a,a+b)
    def law(self):
        R=self.R;R.ready();L=self.L;h=self.hazard();p=self.rate
        old=R.old() if h<1 or any(k[0]in(0,1)for k in R.V.D)else (F(0),)*256
        r,D=R.F.parts(R.V);z=L.add(L.mul(1-p,1-h),L.mul(p,r))
        Q=tuple(L.add(L.mul(z,b),L.mul(p,D.get(y,F(0))))for y,b in enumerate(old))+(L.add(L.mul(1-p,h),L.mul(p,R.V.get(END))),)
        L.check(256,sum(16+qbytes(q)for q in Q)+sum(16+qbytes(q)for q in D.values()),'actual normalized local role mixture row')
        if min(Q)<0 or sum(Q)!=1:raise ArithmeticError('actual local mixture normalization')
        return Q
    def probability(self,y):
        R=self.R;R.ready();L=self.L;p=self.rate;h=self.hazard()
        if type(y)is not int or not 0<=y<=STOP:raise ValueError('actual byte or STOP')
        if y==STOP:return L.add(L.mul(1-p,h),L.mul(p,R.V.get(END)))
        r,d=R.F.parts(R.V,y);z=L.add(L.mul(1-p,1-h),L.mul(p,r))
        return L.add(L.mul(z,R.old(y))if z else F(0),L.mul(p,d))
    def observe(self,y):
        R=self.R;R.ready();L=self.L;p=self.rate;h=self.hazard()
        if type(y)is not int or not 0<=y<=STOP:raise ValueError('actual byte or STOP')
        if y==STOP:
            q=L.add(L.mul(1-p,h),L.mul(p,R.V.get(END)));R.observe(y);return q
        try:
            raw=any(k[0]in(0,1)for k in R.V.D)
            b=R.old(y)if h<1 or raw else F(1)
            V,g=R.F.advance(R.V,y,b if raw else F(1))
            q=L.add(L.mul((1-p)*(1-h),b),L.mul(p,g))
            R._commit_byte(y,V,g);return q
        except BaseException:R.poison=True;raise
    def receipt(self):
        A=self.R.receipt();A.update(actual_cp_bytes=len(self.cp),local_rate=(self.rate.numerator,self.rate.denominator),
            scope='fresh per-symbol mixture, one old PPM and actual grammar observer; both advance on every observation')
        return A

