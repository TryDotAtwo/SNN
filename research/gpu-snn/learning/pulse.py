"""Encode a late affine question by counts and boundary impulses."""
import json
import numpy as np
from fit import need


def fit_centres(x):
    """Empirical least squares conditional on each stored bit."""
    z=x>0
    avg=x.mean(axis=0,dtype=np.float64)
    def level(mask):
        n=mask.sum(axis=0)
        return np.divide(np.sum(x*mask,axis=0,dtype=np.float64),n,
                         out=avg.copy(),where=n!=0)
    pos,neg=level(z),level(~z)
    return (pos+neg)/2,(pos-neg)/2


def coefficients(centres,left,right):
    centre,scale=centres
    left,right=left.astype('f8'),right.astype('f8')
    d=right-left
    return 2*scale*d, ((2*centre-left-right)*d).sum(axis=-1)


def alphabet(width):
    codes=[]
    for h in range(width+1):
        for d in range(-int(h<width),1+int(h>0)):
            before=int(d<0 or (d==0 and h==width))
            end=before+d
            bits=[before]+[int(j<h-end) for j in range(width-1)]+[end]
            need(sum(bits[1:])==h and bits[-1]-bits[0]==d,'one window')
            codes.append((h,d,bits))
    best={}
    for f,u,x in codes:
        for g,v,y in codes:
            k,e=g-f,v-u
            candidate=(sum(x)+sum(y),x,y)
            if (k,e) not in best or candidate<best[k,e]:
                best[k,e]=candidate
    table=np.zeros((2*width+1,5,2,width+1),dtype='u1')
    for k in range(-width,width+1):
        lo,hi=-min(2,width-k),min(2,width+k)
        need({e for i,e in best if k==i}==set(range(lo,hi+1)),'support')
        for e in range(lo,hi+1):
            table[width+k,2+e]=best[k,e][1:]
    return table


def quantize(a,b,width):
    """Maximum common scale guaranteed by simultaneous worst-case bounds."""
    a=np.atleast_2d(a).astype('f8',copy=False)
    b=np.atleast_1d(b).astype('f8',copy=False)
    n=a.shape[1]
    need(width>=2 and len(a)==len(b) and np.isfinite(a).all() and
         np.isfinite(b).all(),'invalid affine query')
    peak=np.max(abs(a),axis=1)
    scale=np.divide(width,peak,out=np.full_like(peak,np.inf),where=peak!=0)
    opposite=np.where(a*np.sign(b)[:,None]<0,abs(a),0.)
    opp=np.sort(opposite,axis=1)[:,::-1]
    sums=np.column_stack((np.zeros(len(a)),opp.cumsum(axis=1)))
    t=np.arange(n+1,dtype='f8')[None,:]
    den=abs(b)[:,None]/2+sums
    limits=np.divide(2*n-.5+t*(width-2.5),den,
                     out=np.full_like(sums,np.inf),where=den!=0)
    scale=np.where(b==0,scale,np.minimum(scale,limits.min(axis=1)))
    scale=np.where(np.isinf(scale),1.,scale)
    k=np.rint(a*scale[:,None]).astype('i4')
    offset=np.rint(b*scale*.5).astype('i4')
    need(np.all(abs(k)<=width) and np.all(scale>0),'coefficient overflow')
    direction=np.sign(offset)[:,None]
    capacity=np.minimum(2,width+direction*k)
    easy=np.where(direction*k>0,capacity,np.minimum(1,capacity))
    def take(limit,wanted):
        return np.minimum(limit,np.maximum(0,wanted[:,None]-(limit.cumsum(1)-limit)))
    n1=take(easy,abs(offset))
    n2=take(capacity-easy,abs(offset)-n1.sum(1))
    e=((n1+n2)*direction).astype('i4')
    need(np.array_equal(e.sum(1),offset),'offset overflow')
    return k,e,scale


class Pulse:
    def __init__(self,folder,fabric):
        info=json.loads((folder/'fit.json').read_text())
        t=info['task']
        m=fabric.m
        self.w=m['bin_ticks']
        self.alphabet=alphabet(self.w)
        keys=sorted(map(int,t['signs']))
        self.keys=np.array(keys)
        self.receiver=np.array([t['away'][str(i)] for i in keys])
        self.sign=np.array([t['signs'][str(i)] for i in keys],dtype='i4')
        delay={path[-1]:len(path)-1 for path in info['paths']}
        delta=np.array([delay[fabric.site[k]] for k in keys])
        self.shape=m['ticks'],m['bands']
        self.half=t['switch']-t['onset']
        self.level=np.array([t['low'],t['high']],dtype='u1')
        self.out=t['high']
        starts=self.w*np.array([t['left'],t['right']])
        self.time=starts[None,:,None]+np.arange(-1,self.w)[None,None,:]-delta[:,None,None]
        self.cols=self.receiver[:,None,None]
        need(self.time.min()>=t['onset'] and self.time.max()<m['ticks'] and
             starts[1]-starts[0]>self.w and 2*self.half<=t['onset'] and
             len(set(self.keys)&set(self.receiver))==0 and len(set(self.receiver))==len(keys),
             'interleaved or noncausal code')

    def packet(self,sign,k,e):
        tape=np.zeros(self.shape,dtype='u1')
        tape[:self.half,self.keys]=self.level[sign.astype('i4')]
        tape[self.half:2*self.half,self.keys]=self.level[1-sign.astype('i4')]
        tape[self.time,self.cols]=self.out*self.alphabet[self.w+self.sign*k,2+self.sign*e]
        return tape
