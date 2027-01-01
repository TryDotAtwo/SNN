"""Exact finite declared joint coefficient family catalogue (original CP587).
No raw observer replay; actual source response equivalence and physical
checkpoint dominance. Source class tape/CPs remain private.
"""
import json,time,hashlib,resource,sys,ast
from pathlib import Path
from array import array
from phase315_content_source import KeyModel,rebase_model,ContentModel,Limits,Work
from lcp_geometry_packet import restore,bind_reference
from latent_content_terms import interpret
from latent_affine_cocycle import family,Chart
from latent_affine_catalogue import Observed,catalogue
from latent_free_terms import head_model

def main(seconds,cells,out):
 t=time.perf_counter();G=json.loads(Path('phase319_content_geometry_packet.geometry.private.json').read_text());A=json.loads(Path('phase319_content_geometry_packet.reference.private.json').read_text());P=json.loads(Path('phase325_affine_joint_fit.json').read_text());s,o,k,target=(bytes.fromhex(G[q])for q in ('source_token','old_token','schedule_token','target_token'));assert hashlib.sha256(Path('phase314_global_target_ledger.private.json').read_bytes()).digest()==target;old=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(old).digest()==o;M=rebase_model(KeyModel.read(Path('phase306_natural_key_geometry.0.cp.private.bin').read_bytes()),old);refcp=Path('phase316_content_birth_fit.proposal.private.bin').read_bytes();F=ContentModel.read(refcp);B=Path('phase317_content_runtime.colors.private.bin').read_bytes();keys=tuple(ast.literal_eval(x)for x in P['variable_keys']);F0=family(F,P['family']['types'],{x[0]for x in keys});assert F0.keys==keys;W0=1<<len(keys);N=G['events'];L=Limits(N*(len(F.ops)+1)**4,cells,seconds);W=Work(N*(len(F.ops)+1)**4,cells,seconds)
 with restore(G['path'],M,L,W,G,source_token=s,old_token=o,schedule_token=k,target_token=target,owner_certified=True)as D:
  R=bind_reference(D,A,G,refcp,B,owner_certified=True);I=interpret(D,F);O0=tuple(sum(x.dim for x in F.types[:i])for i in range(len(F.types)));assert array('I',(O0[D.terms[j].type]+I.colors[j]for j in D.events)).tobytes()==B;records=(L.cells-L.live-len(D.terms))//8;C=Chart(D,F,I,F0,records,owner_certified=True)
  try:
   with Observed(C,owner_certified=True)as O:
    Q=catalogue(O,records=W0,materialize_records=records);w=O.event_wire();assert len(w)==4*N;f=Path(out+'.class_ids.private.bin');f.write_bytes(w);rows=[]
    for i,r in enumerate(Q['representatives']):
     Z=ContentModel.read(r.cp);z=head_model(Z,{}).wire();assert len(z)==r.floor_bytes;X=array('I',O.class_states(r.bits)).tobytes();assert len(X)==4*len(O.classes);p=Path(out+f'.{i}.neutral.private.bin');p.write_bytes(z);q=Path(out+f'.{i}.class_states.private.bin');q.write_bytes(X);rows.append(dict(id=i,assignment=r.assignment,floor_bytes=r.floor_bytes,copied_head_bytes=r.copied_head_bytes,members=r.members,cp_sha256=hashlib.sha256(z).hexdigest(),cp_path=str(p),class_states_sha256=hashlib.sha256(X).hexdigest(),class_states_path=str(q),class_states_bytes=len(X)))
    R0=dict(scope='actual same TRAIN complete declared finite shared affine coefficient family, exact response/physical code dominance, not all architecture or future law',events=N,variables=len(keys),bdd_nodes=len(C.B.nodes),observed_universal_classes=len(O.classes),catalogue={q:v for q,v in Q.items()if q!='representatives'},representatives=len(rows),class_ids=dict(path=str(f),bytes=len(w),sha256=hashlib.sha256(w).hexdigest()),rows=rows,geometry_sha256=G['sha256'],source_token=s.hex(),old_token=o.hex(),seconds=time.perf_counter()-t,named_work=W.n,limits=L.receipt(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  finally:C.close()
 Path(out+'.private.json').write_text(json.dumps(R0,indent=2));P0={q:v for q,v in R0.items()if q not in ('rows','class_ids')};P0['physical_floor_range']=[min(r['floor_bytes']for r in rows),max(r['floor_bytes']for r in rows)]if rows else None;Path(out+'.json').write_text(json.dumps(P0,indent=2));return P0
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
