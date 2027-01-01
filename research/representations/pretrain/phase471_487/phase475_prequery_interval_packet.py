"""Actual proper pre-QUERY raw interval prior, NO observed-query-dependent
start distribution. Context only, uniform physical starts and actual
learned causal STOP; learned direct boundary predicate bank applied
properly with own prior-only normalizers and zero fallback.
Observed query events/tokens and target hits used only for source fitting.
"""
from pathlib import Path
from phase455_shared_latent_span import fields,segments,Hazard,Reader,F
from phase461_joint_boundary_panel import ports,fl,ce
from collections import Counter
import pickle,json,time,resource,sys
def main():
 t=time.monotonic();I=fields();S,old=pickle.loads(Path('phase468_ordered_anchor_packet.private.bin').read_bytes())
 ev=pickle.loads(Path('phase449_fragment_origin.private.bin').read_bytes())
 p=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert p.raw(4)==b'QFC1';lam=F(p.uint(),p.uint())
 p=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert p.raw(4)==b'RSB1';d=p.uint()
 H=json.loads(Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()[0]);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));assert hz.depth<=1 and hz.rate(b'')==0
 p=Reader(Path('phase467_joint_boundary_bank.cp.private.bin').read_bytes());assert p.raw(4)==b'RBC2';bank=[(p.uint(),p.uint(),p.uint())for _ in range(p.uint())];T=sum(w for a,b,w in bank)
 C=Counter();out=[]
 for i,(f,r,E) in enumerate(zip(I,old,ev,strict=True)):
  c,q,y=f;N=len(c);G=segments(c,d);positions=tuple(a for a,b in G);H0=tuple(hz.rate(c[j-1:j])if j else hz.default for j in range(N));v=F(1,N+1);vl=fl(v*S);vh=ce(v*S);neutral=F(0);parts=[];allports=[ports(c,j)for j in range(N+1)]
  C['raw_positions']+=N+1
  for a,b,w in bank:
   g=F(w,T)
   if a==b==0:neutral+=g;continue
   A=tuple(a in p for p in allports);B=tuple(b in p for p in allports);l=h=0;zl=zh=0
   for j,(av,bv) in enumerate(zip(A,B)):
    al=vl if av else 0;ah=vh if av else 0
    if j==N:el=l+al;eh=h+ah
    else:
     hn,hd=H0[j].numerator,H0[j].denominator;el=l*hn//hd;eh=(h*hn+hd-1)//hd;l=l*(hd-hn)//hd+al;h=(h*(hd-hn)+hd-1)//hd+ah
    if bv:zl+=el;zh+=eh
   if not zh:neutral+=g;C['fallback_rows']+=1;continue
   assert zl>0
   parts.append((A,B,(g*S/zh,g*S/zl)))
  if neutral:parts.insert(0,((True,)*(N+1),(True,)*(N+1),(neutral,neutral)))
  # Complete prior weights of ALL actual raw answer hits within context.
  surv=hz.survival(y);rate=hz.rate(y);hits=[];pl=ph=F(0)
  for s,e,_,_ in r['hits']:
   h=surv*(1 if e==N else rate)*v
   lo=sum(a[2][0]for a in parts if a[0][s]and a[1][e])*h;hi=sum(a[2][1]for a in parts if a[0][s]and a[1][e])*h
   assert 0<=lo<=hi;pl+=lo;ph+=hi;hits.append((s,e,lo,hi))
  fragment=q.split(bytes((d,)));assert len(fragment)==len(E)
  Q=[]
  for j,(B,D,ids,NN,_) in enumerate(E):
   assert NN==len(G)and NN>0 and D==F(len(ids),NN)
   # Previous observed raw query event before current fragment, sentinel None.
   Q.append((None if j==0 else fragment[j-1],(1-lam)*B+lam*D,tuple(sorted(ids))))
  assert 0<=pl<=ph
  out.append(dict(length=N,hazards=H0,uniform=v,components=tuple(parts),positions=positions,events=tuple(Q),hits=tuple(hits),target_prior=(pl,ph),direct=r['direct']))
  C['frames']+=1;C['proper_components']+=len(parts);C['query_events']+=len(Q);C['raw_context_hits']+=len(hits);C['source_no_context_hit']+=not hits
 Path('phase475_prequery_interval_packet.private.bin').write_bytes(pickle.dumps(out))
 O=dict(scope='actual prequery context-only proper raw interval prior, learned direct boundary bank and contextual causal STOP but NO query-derived start. Query source old QFC conditional fragment probabilities and previous observed event routing keys; all raw actual matches. No answer offset/heldout.',counts=dict(C),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase475_prequery_interval_packet.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
