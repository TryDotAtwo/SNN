"""Actual input-only raw source/query binding geometry, no answers.
Lossless CP code cost, not semantic quality or strongest input NLL."""
import json,base64,time,resource
from pathlib import Path
from collections import Counter
from phase194_joint_local import read_jml
from role_capture_ppm import captures
from causal_span_binding import geometry
t=time.perf_counter();_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;T=Counter();C=Counter();length=Counter();frames=0;roles=Counter()
for q in map(json.loads,open('prontoqa_train_inputs.jsonl')):
 s,w=(base64.b64decode(q[k],validate=True)for k in ('source','query'));frames+=1
 A=tuple(captures(G,s,0));B=tuple(captures(G,w,1));D={(ns,v)for r,ns,v,a,b in A if ns is not None and v}
 C['source_capture_occurrences']+=len(A);C['query_capture_occurrences']+=len(B);C['same_namespace_full_query_capture_matches']+=sum((ns,v)in D for r,ns,v,a,b in B);C['any_full_query_capture_matches']+=sum(v in {v0 for _,_,v0,_,_ in A}for _,_,v,_,_ in B)
 g,S,z=geometry(s,w);T.update(g);C['frames_with_copy']+=bool(g['copies']);C['frames_strict_shorter']+=g['coded_bytes']<g['baseline_bytes'];length.update(x.end-x.start for x in S if x.kind)
 for r,ns,v,a,b in B:
   roles[(r,ns)]+=1
out=dict(scope='actual input-only source-conditioned lossless span program geometry, no answer training and not PPM comparison',frames=frames,raw_query_bytes=sum(g['coded_bytes']*0 for g in [])+sum(len(base64.b64decode(q['query']))for q in map(json.loads,open('prontoqa_train_inputs.jsonl'))),grammar_templates=len(G.templates),token_merges=len(G.tok.merges),geometry=dict(T),capture_geometry=dict(C),observed_query_roles=len(roles),copied_span_length_histogram={str(k):v for k,v in sorted(length.items())},actual_method_code_bytes=4,paid_raw_literal_saving_bytes=T['baseline_bytes']-T['coded_bytes']-4,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase211_binding_geometry.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
