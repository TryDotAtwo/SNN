"""Complete actual A/B/C/D block grammar for arbitrary ordered learner.
A=fresh suffix crossing delimiter; B=inherited active stops at used
prefix; C=inherited survival across body and delimiter; D=within-body
complete spans. Directed nonnegative fixed grid. No context span roster.
"""
import pickle,json,time,sys,resource
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
from fractions import Fraction as F
from raw_context_type_tree import read,type_of
from raw_context_type_projection import read_overrides
from phase429_natural_raw_ppm import fields
from phase461_joint_boundary_panel import fl,ce
from causal_native_package import Reader

def main(sec):
 st=time.monotonic();I=fields();S,P=pickle.loads(Path('phase472_matched_bank_packet.private.bin').read_bytes());S0,M=pickle.load(open('phase500_content_count_moments.private.bin','rb'));assert S==S0
 T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes());O=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes());r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint()
 @lru_cache(None)
 def typ(w):return O.get(w,type_of(T,w))
 zero=(0,0);one=(S,S)
 def add(a,b):return a[0]+b[0],a[1]+b[1]
 def rate(a,p,q):return a[0]*p//q,(a[1]*p+q-1)//q
 def mul(a,b):return a[0]*b[0]//S,(a[1]*b[1]+S-1)//S
 def sparse(D):return tuple((k,l,h)for k,(l,h)in sorted(D.items())if h)
 def sm(D):return (sum(l for k,(l,h)in D.items()),sum(h for k,(l,h)in D.items()))
 def ac(D,t,x):D[t]=add(D.get(t,zero),x)
 C=Counter();out=[];lim=0
 with open('phase504_all_span_block_factors.private.bin','wb')as fo:
  pickle.dump((S,len(I)),fo,protocol=5)
  for i,(xyz,r,m)in enumerate(zip(I,P,M,strict=True)):
   c,q,y=xyz;n=len(c);H=r['hazards'];hs=tuple((x.numerator,x.denominator)for x in H);chunks=[];a=0
   for j,v in enumerate(c):
    if v==d:chunks.append((a,j));a=j+1
   chunks.append((a,n));cg=[];total=zero
   for cmp in r['components']:
    co=cmp['coefficient'];fresh=tuple((fl(l*co[0]),ce(h*co[1]))for l,h in cmp['starts']);mask=cmp['end_weights'];incoming=zero;allmass=zero;blocks=[]
    for a,b in chunks:
     A={};B={};D={};Cj=zero;full=typ(c[a:b]);cut=b<n
     for s in range(a,b+1):
      if not fresh[s][1]:continue
      v=fresh[s]
      if s==n and mask[n]:ac(D,typ(b''),v)
      for e in range(s+1,b+1):
       if e==n:stop=v
       else:
        p,q0=hs[e];stop=rate(v,p,q0);v=rate(v,q0-p,q0)
       if mask[e]:ac(D,typ(c[s:e]),stop)
       C['within_visits']+=1
      if cut:ac(A,typ(c[s:b]),v)
     v=one
     for e in range(a,b+1):
      if e==n:stop=v
      else:
       p,q0=hs[e];stop=rate(v,p,q0);v=rate(v,q0-p,q0)
      if mask[e]:ac(B,typ(c[a:e]),stop)
      C['incoming_visits']+=1
     if cut:Cj=v
     allmass=add(allmass,add(sm(D),mul(incoming,sm(B))));incoming=add(sm(A),mul(incoming,Cj));blocks.append((a,b,full,sparse(A),sparse(B),Cj,sparse(D)));C['active_A']+=len(blocks[-1][3]);C['active_B']+=len(blocks[-1][4]);C['active_D']+=len(blocks[-1][6]);C['blocks']+=1
    total=add(total,allmass);hits=tuple((s,e,fl(F(l,S)*co[0]*S),ce(F(h,S)*co[1]*S))for s,e,l,h in cmp['hits']);cg.append((tuple(blocks),hits))
   chk=m['context_mass'];assert max(total[0],chk[0])<=min(total[1],chk[1]);lim=max(lim,total[1]-total[0]);pickle.dump((i,tuple(cg),m['query'],m['target_counts'],m['context_target'],m['raw'],m['direct'],m['fixed'],m['raw_weight']),fo,protocol=5);C['frames']+=1
   if (i+1)%100==0:print(i+1,dict(C),round(time.monotonic()-st,2),flush=True)
   if time.monotonic()-st>sec:raise TimeoutError
 out=dict(scope='complete actual all-span block-factor grammar including variable arbitrary ordered content-state programs; directed neutral context mass overlap against Phase500 in every frame; private factors/physical hits not published',counts=dict(C),maximum_neutral_grid_width=lim,grid_bits=S.bit_length()-1,seconds=time.monotonic()-st,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,private_bytes=Path('phase504_all_span_block_factors.private.bin').stat().st_size)
 Path('phase504_all_span_block_factors.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main(float(sys.argv[1]))
