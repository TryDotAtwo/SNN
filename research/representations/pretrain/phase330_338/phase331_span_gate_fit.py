"""Exact directed complete-span lexical rate point and all-rate upper.
Numeric optimization proposes only; exact finite rational point and concavity
certificate on the full interval [0,1] from earlier owner chart. Excludes no
other context/lexical condition and is not yet a portable physical model.
"""
import json,math,resource,struct,sys,time
from pathlib import Path
from fractions import Fraction as F
from predictive_state_operations import ticks,ln2_ticks
from phase330_completed_span_panel import dy

def main(seconds,out,charts=None):
    t=time.monotonic();J=json.loads(Path('phase330_completed_span_panel.json').read_text());A=[];bits=24;S=1<<bits
    if charts is None:charts=[f'phase330_completed_span_panel.{j}.private.bin'for j in range(2)]
    # Derivative of rational likelihood is in natural logs. Convert the
    # directed integer sum to log2 with exact existing ln2 bounds.
    l2,h2=ln2_ticks(bits);assert 0<l2<=h2
    for j,path in enumerate(charts):
        V=tuple(struct.iter_unpack('<QQQqQq',Path(path).read_bytes()));assert len(V)==J['spans'];R=[]
        import numpy as np
        for h,n,a,b,c,d in V:
            if n:R.append((F(h,n)*dy(a,b),F(h,n)*dy(c,d)))
        r=np.asarray([float((a+b)/2)for a,b in R]);x=r-1
        def grad(z):return np.sum(x/(1+z*x))
        # Exact unknown optimum conservatively bracketed by tangent at
        # selected rational, so no numerical stopping assumption.
        lo=0.;hi=1.
        if grad(0.)<=0:lam=F(0)
        else:
            D=1<<len(R).bit_length()
            for _ in range(D.bit_length()):
                m=(lo+hi)/2
                if grad(m)>0:lo=m
                else:hi=m
            lam=F(min(D-1,max(0,round((lo+hi)*D/2))),D)
        raw=[0,0];g=[0,0]
        for i,(a,b)in enumerate(R):
            if i%1024==0 and time.monotonic()-t>seconds:raise TimeoutError('actual directed control deadline')
            u=1-lam+lam*a;v=1-lam+lam*b;assert 0<u<=v
            raw[0]+=ticks(u,bits)[0];raw[1]+=ticks(v,bits)[1]
            x=(a-1)/u*S;y=(b-1)/v*S;g[0]+=x.numerator//x.denominator;g[1]+=-((-y.numerator)//y.denominator)
        # Positive worst endpoint tangent correction, in natural logs:
        z=max(F(0),-lam*g[0],(1-lam)*g[1]);du=z*S/l2;up=raw[1]-((-du.numerator)//du.denominator)
        A.append(dict(context=j,events=len(V),active=len(R),lambda_num=lam.numerator,lambda_den=lam.denominator,raw_bits=[v/S for v in raw],all_rate_raw_upper_bits=up/S,gradient_ticks=g))
    B=dict(scope='actual full causal lexical span fixed-rate point and continuous all-rate bound, no physical code charge or trained checkpoint yet',rows=A,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2],sys.argv[3:]or None),indent=2))
