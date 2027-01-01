"""Actual HQT1 TRAIN raw query source for coherent latent position
transport. Old accepted JLG target inverse from exact directed native
LGT1+RQT1, initial prior complete raw context incl STOP. No response
bytes, labels, offsets or heldout in this training tape. Same uniform
independent copy control and actual maximal matched-run birth stats.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase416_raw_gate_reader import Gate
from recovered_source_base import dy
from directed_source_score import score,fit_rate
from fractions import Fraction as F
from collections import Counter
import struct,json,time,resource,hashlib

def dyadic(x,upper):
 assert x>0;n,d=x.numerator,x.denominator;k=n.bit_length()-d.bit_length()
 if (n<d<<k if k>=0 else n<<(-k)<d):k-=1
 e=k-63
 q=F(x,1<<e)if e>=0 else x*(1<<(-e));m=-((-q.numerator)//q.denominator)if upper else q.numerator//q.denominator
 if m==1<<64:m=1<<63;e+=1
 assert 1<<63<=m<1<<64;return m,e
def main():
 t=time.monotonic();I=fields();Z=Path('phase429_raw_event_tape.private.bin').read_bytes();L=Path('phase431_local_gate_tape.private.bin').read_bytes();K,T=struct.unpack_from('<QQ',Z,4);assert K==3 and L[:4]==b'LGT1'and struct.unpack_from('<Q',L,4)[0]==T;G=Gate.read(Path('phase431_learned_local_gate.cp.private.bin').read_bytes(),K);H=[F(*x)for x in json.loads(Path('phase429_raw_sequence_ppm.json').read_text())['stop_hazards']]
 B=bytearray(b'HQT1'+struct.pack('<Q',len(I)));P=[];f=-1;lp=12;copied=runs=within=events=0;C=None;N=0
 for e in range(T):
  y,j,flags=struct.unpack_from('<HHB',Z,20+37*e)
  if flags&1:f+=1;prior=(*I[f][0],256);N=len(prior);C=Counter(prior);B.extend(struct.pack('<Q',N));B.extend(struct.pack('<'+'H'*N,*prior));B.extend(struct.pack('<Q',len(I[f][1])+1));q=I[f][1];s=I[f][0];pos=0
  else:
   j0,k=struct.unpack_from('<HB',L,lp);lp+=3;key=L[lp:lp+k];lp+=k;n,ds,a,b,c,d=struct.unpack_from('<QQQqQq',L,lp);lp+=48;assert j==j0;r=G.rate(j,key);rl=1-r+r*dy(a,b);ru=1-r+r*dy(c,d);assert 0<rl<=ru
  if j!=1:continue
  assert not flags&1
  if y==256:invL=invU=1/H[j]
  else:
   a,b,c,d=struct.unpack_from('<QQqq',Z,20+37*e+5);invL=dy(a,c)/(1-H[j]);invU=dy(b,d)/(1-H[j])
  il,iu=invL/ru,invU/rl;assert 0<il<=iu;ml,el=dyadic(il,False);mh,eh=dyadic(iu,True);B.extend(struct.pack('<HQQqq',y,ml,mh,el,eh));P.append((F(C[y],N)*il,F(C[y],N)*iu));events+=1
  if y==256:
   # Source-only maximal exact run births, not runtime given span.
   while pos<len(q):
    a=0;b=len(q)-pos+1
    while a+1<b:
     m=(a+b)//2
     if s.find(q[pos:pos+m])>=0:a=m
     else:b=m
    if a:copied+=a;runs+=1;within+=a-1;pos+=a
    else:pos+=1
 assert f+1==len(I)and lp==len(L)and events==sum(len(f[1])+1 for f in I)
 Path('phase441_query_alignment.private.bin').write_bytes(B);S=1<<24;O=fit_rate(P,24);U=min(q[3]for q in O)/S;O.append((F(0),0,0,0));best=max(O,key=lambda x:x[1]);R=dict(scope='actual natural TRAIN query-only HQT1, exact existing learned JLG inverse target interval; coherent alignment source, independent uniform byte-copy direct control and maximal actual matched-run proposal, no response/heldout',frames=len(I),query_events=events,total_prior_positions=sum(len(f[0])+1 for f in I),max_prior_positions=max(len(f[0])+1 for f in I),matched_run_bytes=copied,matched_runs=runs,within_run_transitions=within,greedy_lambda=[copied,events+1],greedy_eta=[within,max(1,events-len(I)+1)],independent_best_rate=[best[0].numerator,best[0].denominator],independent_raw_gain=[best[1]/S,best[2]/S],independent_all_rate_upper=U,tape_bytes=len(B),tape_sha256=hashlib.sha256(B).hexdigest(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase441_natural_query_alignment_source.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
