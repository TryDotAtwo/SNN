"""Actual exact source-only existing strongest JQG2 query donor assignments.
Reuse actual physical renderer/extractor and previous complete query masses;
new relational factor may only change weights, not invent a target renderer.
No train answers, frozen test or new raw observer replay.
"""
import json,pickle,base64,hashlib,time,sys,resource
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from phase244_latent_key_geometry import load
from causal_join_emitter import View
from causal_completed_span import Provider,STOP
from phase353_maximal_repeat_geometry import repeats
from joint_latent_parse import Limits,Refused
from predictive_state_operations import ticks

def main(sec,cells,out):
    t=time.monotonic();base,bank,G,D,w,*_=load();old,source,_,donors,rows,H=pickle.loads(Path('phase297_virtual_query_counts.private.bin').read_bytes());Z=Path('prontoqa_train_inputs.jsonl').read_bytes();assert old==hashlib.sha256(base).hexdigest()and source==hashlib.sha256(Z).hexdigest()and len(H)==1000;X=tuple(tuple(base64.b64decode(r[k],validate=True)for k in ('source','query'))for r in map(json.loads,Z.splitlines()));assert len(X)==len(H);L=Limits(1<<32,cells,sec);R=[];C=[Counter()for _ in D];peak=0;reason=None
    try:
        for i,((s,q),B)in enumerate(zip(X,H,strict=True)):
            P=Provider(G,2);words=[];ports=[]
            for y in (*s,STOP):
                e=P.push(y)
                if e is not None:
                    K=tuple(zip(G.templates[e.template].namespaces,e.arguments));J=tuple(range(len(words),len(words)+len(K)));words.extend(K);ports.append(J)
            atoms,inc,_=repeats(words);K=tuple(sorted(atoms,key=lambda a:(-len(atoms[a]),a)));a0=tuple(K);A=[]
            with View(G,bank,((0,s),),1,L,cache_cells=cells)as V:
                for j,r in enumerate(D):
                    Q=[];C[j]['frames']+=1
                    for E in r.assignments(V):
                        x=r.render.apply(E,V.bank,L);v=tuple(E[k]for k in r.render.variables);hit=x==q;Q.append((v,hit));C[j]['assignments']+=1;C[j]['hit_assignments']+=hit;C[j]['all_output_values_have_atom']+=all(any(a in p for _,a in a0)for p in v)
                    L.charge(1+len(Q));C[j]['active_frames']+=bool(Q);C[j]['hit_frames']+=any(h for v,h in Q);peak=max(peak,len(Q));A.append(tuple(Q))
            R.append((tuple(words),tuple(ports),a0,tuple(A),B));L.charge(1)
        assert len(R)==len(X)
    except (Refused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    complete=len(R)==len(X)and reason is None
    if complete:Path(out+'.private.bin').write_bytes(pickle.dumps((old,source,w,tuple(R)),protocol=5))
    Q=dict(scope='actual same structured TRAIN source already accepted two physical JQG2 query renderers/extractors complete prior assignments, old query law reused; no new fit, labels or heldout',source_token=source,old_sha256=old,complete=complete,frames=len(R),expected=len(X),recipe_count=len(D),rows=list(map(dict,C)),peak_assignments_one_recipe=peak,reason=reason,limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(Q,indent=2));return Q
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
