"""Exact interval certificate of both frozen FIT raw likelihoods and wire price.
No previously scored conditional query is evaluated.
"""
import math,time,json,hashlib
from fractions import Fraction as Q
from pathlib import Path
from wtq_grouped_attention import source
from wtq_grouped_deploy import load,pack
PREC=64;S=1<<PREC
def atanh(a,b):
 z=(S*a//b,(S*a+b-1)//b);z2=(z[0]*z[0]//S,(z[1]*z[1]+S-1)//S);p=z;L=U=0
 for k in range((PREC+2)//3+1):
  d=2*k+1;L+=2*p[0]//d;U+=(2*p[1]+d-1)//d;p=(p[0]*z2[0]//S,(p[1]*z2[1]+S-1)//S)
 return L,U+1
LN2=atanh(1,3)
def ln(n):
 e=n.bit_length()-1;z=1<<e;lo,hi=atanh(n-z,n+z);return lo+e*LN2[0],hi+e*LN2[1]
def lnf(x):
 a=ln(x.numerator);b=ln(x.denominator);return a[0]-b[1],a[1]-b[0]
def go():
 t=time.perf_counter();R=json.loads(Path('wtq_grouped_freeze.json').read_text());D,_,_=source();bases=Path('wtq_grouped_base.bin').read_bytes();M=[]
 for a in R['arms']:
  b=Path('wtq_grouped_'+a['name']+'.bin').read_bytes();assert hashlib.sha256(b).hexdigest()==a['sha'];cp=pack(bases,b);Path('wtq_grouped_'+a['name']+'_full.bin').write_bytes(cp);M.append(load(cp))
 L=[[0,0]for _ in M];checks=0;maxbits=0
 for idx,(q,p,y,g)in enumerate(D):
  raw=(Path('wikitablequestions_v102_train')/p).read_bytes();B=M[0].B.p(y)
  for j,m in enumerate(M):
   # Choose resolution from base floor, actual doc count and path lengths.
   a=m.prior(__import__('wtq_grouped_attention').tokens(q))[0]*B;N=sum(len(x.split(b'\t'))for x in raw.splitlines());dep=max(len(p)for p in m.programs)
   bits=max(64,a.denominator.bit_length()-a.numerator.bit_length()+2+(dep+2)*(N+1).bit_length()+(len(D)+1).bit_length());maxbits=max(bits,maxbits);lo,hi=m.interval(raw,q,y,1<<bits);assert 0<lo<=hi<=1
   l=lnf(lo)[0];h=lnf(hi)[1];L[j][0]+=l;L[j][1]+=h
   if idx==0:assert lo<=m.probability(raw,q,y)<=hi;checks+=1
  if (idx+1)%1000==0:print('certified',idx+1,time.perf_counter()-t,flush=True)
 out=dict(docs=len(D),max_probability_precision_bits=maxbits,ln_scale_bits=PREC,arms=[],exact_one_query_checks=checks,seconds=time.perf_counter()-t)
 for a,b in zip(R['arms'],L):out['arms'].append(dict(name=a['name'],raw_nll_interval=[-b[1]/S,-b[0]/S],fixed_integer_ll=[str(x)for x in b],wire=a['wire'],numeric_fit_nll=a['fit']['nll']))
 d=[L[1][0]-L[0][1],L[1][1]-L[0][0]];w=R['arms'][1]['wire']-R['arms'][0]['wire'];out['gain_interval']=[d[0]/S,d[1]/S];out['priced_gain_interval']=[(d[0]-w*8*LN2[1])/S,(d[1]-w*8*LN2[0])/S];out['certified_strict']=d[0]-w*8*LN2[1]>0;Path('wtq_grouped_certify.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':go()
