"""Actual complete TRAIN raw-prefix typed graph witness proposal.
Use previously source-proposed lens structure only as neutral writer;
root target only, no gold output. Enumerate positive direct/2-edge
path offers, exact prior typed bag multiplicity, full witness row total
on HIT uses. Not actual raw likelihood or all operation exclusion.
"""
from pathlib import Path
from recovered_source_base import fields
from raw_typed_grammar import Grammar
from hierarchical_role_lens import RootProvider,Hierarchy,Lens,Alternative,Forest
from hierarchical_relation_acquire import Acquisition
from point_role_writer import Template
from joint_latent_parse import Limits,Refused
from fractions import Fraction as F
from collections import Counter
import json,time,sys,resource

def main(sec,cells,work,out):
 t=time.monotonic();I=fields();G=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());P=RootProvider(G);L=[];R=[];n=P.types
 for q in json.loads(Path('phase392_nested_strong_grammar.private.json').read_text()):
  i,k=q['role'];s=P.schemas[i][k];a=tuple(bytes.fromhex(x)for x in q['anchors']);sig=tuple((s[0],(n+j,))for j in range(len(a)-1));n+=len(sig);R.append((i,k,len(L)));L.append(Lens(s,(Alternative(Template(a,sig),(-1,)*len(sig)),),tickets=(1,0)))
 H=Hierarchy(n,tuple(L),tuple(sorted(R)));Z=Limits(work,cells,sec);A=Acquisition(P,H,Z,parent_only=True,owner_certified=True);cnt=0;reason=None;expected=sum(sum(1 for _ in G.blocks(w,bool(j)))for a,b in I for j,w in enumerate((a,b)));R0=[]
 try:
  for i,(a,b) in enumerate(I,1):
   A.frame()
   for j,w in enumerate((a,b)):
    for body,d in G.blocks(w,bool(j)):
     with Forest(P,H,body,Z) as T:A.add(T)
     cnt+=1
   if i%100==0:print('complete source frames',i,'blocks',cnt,'offers',len(A.evidence),'seconds',round(time.monotonic()-t,2),flush=True)
  A.seal(expected,len(I))
 except (Refused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
 receipt=A.receipt();out0=dict(scope='complete offered chronological actual TRAIN typed positive direct/two-edge witness, no answer/test; HPR neutral observed writer, output root only',receipt=receipt,expected_events=expected,reason=reason,seconds=time.monotonic()-t,named=Z.receipt(),RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if receipt['complete']:
  E=A.evidence;T=[(c,v)for c,v in E.items()if c.right is not None and v.strict_novel];out0.update(strict_novel_candidates=len(T),max_strict_novel_hits=max((v.strict_novel for c,v in T),default=0),max_composed_hits=max((v.hits for c,v in E.items()if c.right is not None),default=0),max_direct_hits=max((v.hits for c,v in E.items()if c.right is None),default=0))
  # New strict endpoint exposure is selection priority, not raw NLL.
  # Equal maximal counts: prefer stronger observed witness concentration,
  # larger support, then smaller actual projected writer+schema wire.
  if T:
   top=max(v.strict_novel for c,v in T);Q=[]
   for c,v in T:
    if v.strict_novel!=top:continue
    h,s=c.writer_schema(P,H);cost=len(h.wire())+len(s.wire())+len(c.wire());Q.append((c,v,h,s,cost))
   Q.sort(key=lambda r:(-F(r[1].hit_witnesses,r[1].all_witnesses_on_hit_uses),-r[1].hits,r[4],r[0].wire()))
   c,v,h,s,cost=Q[0];out0['selected']=dict(target_role=list(c.target[1]),hits=v.hits,strict_novel=v.strict_novel,novel=v.novel,target_occurrences=A.targets[c.target],matched_witnesses=v.hit_witnesses,all_witnesses_on_hit_uses=v.all_witnesses_on_hit_uses,projected_lenses=len(h.lenses),writer_bytes=len(h.wire()),schema_bytes=len(s.wire()),candidate_wire_bytes=len(c.wire()),proposal_cost_bytes=cost,max_novel_tie_count=len(Q));Path(out+'.candidate.private.bin').write_bytes(c.wire());Path(out+'.writer.private.bin').write_bytes(h.wire());Path(out+'.schema.private.bin').write_bytes(s.wire());Path(out+'.whole_hierarchy.private.bin').write_bytes(H.wire())
 A.close();Path(out+'.json').write_text(json.dumps(out0,indent=2));print(json.dumps(out0))
if __name__=='__main__':main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
