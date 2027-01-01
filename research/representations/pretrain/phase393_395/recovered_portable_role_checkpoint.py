"""Portable complete causal role-model state at an observed reset boundary.
Actual raw TRAIN source replay; no score or answer access. The old PPM
owner is advanced by exactly its observation state updates (without
recomputing known probability); old grammar frozen state and additional
conditional role state reuse existing atom IDs. Private model bytes stay
local. Online all-path decoder still a distinct execution task.
"""
from pathlib import Path
from recovered_source_base import fields,descriptor,u
from recovered_ppm_reader import Model as PPMModel,Reader as PPMReader
from recovered_causal_role_grammar import Bank,Grammar,Adaptive
from recovered_role_state_codec import context_wire,context_read
from phase165_joint_raw_grammar import Gen
from causal_native_package import Reader,blob,finish
import json,time,sys,resource
from collections import Counter,defaultdict

def advance(R,w):
 # Same observable state transition as recovered_ppm_reader.Reader.observe
 # with its probability computation omitted; no training update changed.
 for y in w:
  R._update(b'',y);s=R.last[::-1]
  for i in range(1,len(s)+1):
   k=s[:i]
   if k not in R.C:
    if R.used+2>R.M.cap//12:R.dropped+=1;break
    R.C[k]=Counter();R.used+=2
   R._update(k,y)
  R.last=(R.last+bytes((y,)))[-R.M.d:]if R.M.d else b'';R.offset+=1
 R.fields+=1;R.offset=0

def restore(z):
 R=Reader(z);assert R.raw(4)==b'RCP1';cp=R.blob();p=PPMReader.restore(R.blob());g=Gen.read(R.blob());state=R.blob();q=Reader(cp);assert q.raw(4)==b'RCR1';old=q.blob();mode=q.uint();ri=(q.uint(),q.uint());ro=(q.uint(),q.uint());assert mode==0 and p.reset_boundary();finish(q,cp);r=Reader(old);assert r.raw(4)==b'JMR1'and r.blob()==p.M.wire()and r.blob()==b'JAG1'+blob(g.G.wire());a,b=r.uint(),r.uint();assert 0<a<b and not g.G.tok.merges;finish(r,old);assert all(0<=i<len(g.G.templates) and 0<=k<len(g.G.templates[i].namespaces) for i,k in (ri,ro));atoms=tuple(w for w,n in g.atoms);C=context_read(state,atoms);finish(R,b'RCP1'+blob(cp)+blob(p.snapshot())+blob(g.wire())+blob(context_wire(C,{w:i for i,w in enumerate(atoms)})));return cp,p,g,C,ri,ro

def main(I,G,cp,ri,ro,out):
 t=time.monotonic();P=PPMReader(PPMModel.read(descriptor(I)[0]));M=Adaptive(G);B=Bank(G,ri,ro,0)
 for a,b in I:
  B.frame()
  for j,w in enumerate((a,b)):
   advance(P,w)
   for body,d in G.blocks(w,bool(j)):B.complete(body)
   M.update(w,j)
 assert P.reset_boundary();g=M.frozen();atoms=tuple(w for w,n in g.atoms);ids={w:i for i,w in enumerate(atoms)};C={x:v for x,v in B.C.items()if sum(v.values())};s=context_wire(C,ids);p=P.snapshot();z=b'RCP1'+blob(cp)+blob(p)+blob(g.wire())+blob(s);C0,P0,G0,R0,ri0,ro0=restore(z);assert C0==cp and P0.snapshot()==p and G0.wire()==g.wire() and C==R0 and ri==ri0 and ro==ro0 and P0.law()==P.law();Path(out+'.private.bin').write_bytes(z)
 R=dict(scope='actual complete reset-boundary state replay and canonical decoded round trip of causal raw conditional grammar; no output/test, full sampler and GPU not validated',frames=len(I),raw_bytes=sum(len(a)+len(b)for a,b in I),cp_bytes=len(cp),ppm_state_bytes=len(p),old_grammar_state_bytes=len(g.wire()),context_state_bytes=len(s),portable_total_bytes=len(z),ppm_contexts=len(P.C),ppm_native_records=P.used,ppm_dropped=P.dropped,max_ppm_count_bits=max(n.bit_length()for row in P.C.values()for n in row.values()),next_ppm_law_exact_equal=True,restored_role_state_equal=True,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':
 phase=json.loads(Path(sys.argv[3]).read_text());main(fields(),Grammar.read(Path(sys.argv[1]).read_bytes()),Path(sys.argv[2]).read_bytes(),tuple(phase['context_input_role']),tuple(phase['output_role']),sys.argv[4])
