"""Streaming pure-role shadow semantic forest; strong JML input remains unchanged.
No answer seen during forest/proposal generation. The common input
normalizer across raw fields cancels at final query posterior.
"""
from fractions import Fraction as F
from joint_latent_parse import Arithmetic,RoleProvider,lift_field,Refused
from latent_relation_memory import classifier,POSITION
from latent_fact_forest import Arena,ForestCarrier,insert_only
from role_capture_ppm import captures

def frame_forest(A,P,M,rows,token,dag_cells,precision):
    if not insert_only(P):raise Refused('actual insert-only carrier; general direct fallback')
    # Fields are actual raw immutable data. Provider constructed and
    # consumed immediately; references never cross M.update.
    FIELDS=tuple(dict(j=j,w=w)for j,w,pl,pu,l in rows)
    binding=P.fact_wire();grammar=P.G.wire();R=Arena(A,dag_cells)
    try:
        R.take(len(binding)+len(grammar)+4);A.L.charge(len(binding)+len(grammar));C=ForestCarrier(A,P,R,FIELDS);D=classifier(P)
        def need(j,t,s):return bool(P.demand.get((j,t),(tuple(frozenset()for _ in P.G.templates[t].namespaces),False))[0][s]&POSITION)
        V=C.initial()
        for i,(j,w,PL,PU,length) in enumerate(rows):
            provider=RoleProvider(M.snapshot(j));V=lift_field(A,M=provider.field,w=w,j=j,old_prefix=tuple(zip(PL,PU)),K=None,initial=V,carrier=C,classifier=D,positions=P.positions,span_required=need,capture_provider=provider,gate=F(1));V=C.boundary(V,i)
            del provider;M.update(w,j)
        root=C.finish(V)
        return R.seal(root,P,token,binding,grammar,C.receipt(),compact=True)
    except BaseException:R.close();raise

if __name__=='__main__':
 import sys,json,time,base64,resource
 from pathlib import Path
 from phase194_joint_local import read_jml
 from role_capture_ppm import Packet
 from latent_relation_memory import template_program
 from joint_latent_parse import Limits
 t=time.perf_counter();sec=float(sys.argv[1]);n=int(sys.argv[2]);records=int(sys.argv[3]);I=tuple((base64.b64decode(z['source'],validate=True),base64.b64decode(z['query'],validate=True))for z in map(json.loads,open('prontoqa_train_inputs.jsonl')));p,g,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());P=template_program(M.G,tuple((j,k)for j in range(2)for k in range(len(M.G.templates))));Q=Packet(I,p,Path('phase170_ppm_byte.private.bin').read_bytes(),trusted=True);L=Limits(sys.maxsize,records,sec);A=Arithmetic(L,Q.prec);it=iter(Q);done=0;nodes=0;deltas=0;peak=0;largest=0;reason=None
 try:
  for k in range(min(n,len(I))):
   rows=(next(it),next(it))
   with frame_forest(A,P,M,rows,k,(records-L.live)//2,Q.prec)as T:
    done+=1;nodes+=len(T.nodes);deltas+=len(T.deltas);largest=max(largest,len(T.nodes));peak=max(peak,T.cells)
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 Q.close();out=dict(scope='actual TRAIN input-only pure-role shadow fact forest, no answers, no fitted operations, normalized separately from JML local input',complete=done==len(I),frames=done,expected_frames=len(I),allocated_named_cap=records,arena_peak=peak,retained_nodes_total=nodes,retained_deltas_total=deltas,largest_nodes=largest,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase199_shadow_forest.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
