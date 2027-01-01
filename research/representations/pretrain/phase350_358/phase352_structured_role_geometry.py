"""Actual authorized structured raw TRAIN input/query geometry, not labels.
Existing source-learned grammar only. All ordered argument positions and
actual typed overlap/length-two relation witness support, causal earlier
completed spans. No answer file, frozen evaluation, or target fitting.
"""
import base64,json,hashlib,time,sys,resource
from pathlib import Path
from collections import Counter,defaultdict
from causal_completed_span import Provider,STOP
from phase194_joint_local import read_jml

def main(sec,out):
    t=time.monotonic();m=json.loads(Path('prontoqa_train_metadata.json').read_text());p=Path('prontoqa_train_inputs.jsonl');z=p.read_bytes();assert hashlib.sha256(z).hexdigest()==m['input_sha256'];raw=tuple(tuple(base64.b64decode(r[k],validate=True)for k in ('source','query'))for r in map(json.loads,z.splitlines()));assert sum(map(lambda x:sum(map(len,x)),raw))==m['source_query_bytes'];A=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes())[2];P=Provider(A.G,2);adj=defaultdict(set);rev=defaultdict(set);prior=set();role=Counter();sig=Counter();C=[Counter(),Counter()];spans=events=stops=peak=0
    # Namespace IDs are the actual learned grammar's raw argument
    # interface, not a semantic entity or ontology assumption.
    for ab in raw:
        for w in ab:
            word=[]
            for y in (*w,STOP):
                events+=1;word.append(y);e=P.push(y)
                if e is None:continue
                if time.monotonic()-t>sec:raise TimeoutError('complete structured source geometry deadline')
                assert P.render(e)==tuple(word);word.clear();spans+=1;stops+=e.final;T=A.G.templates[e.template];k=tuple(zip(T.namespaces,e.arguments));r=C[e.phase];sig[e.phase,tuple(T.namespaces)]+=1;role[e.phase,len(k)]+=1;r['spans']+=1;r['args']+=len(k);r['arg_seen']+=sum(x in prior for x in k);r['all_args_seen']+=bool(k)and all(x in prior for x in k)
                old_edges=set();new=[]
                for i,x in enumerate(k):
                    for j,y0 in enumerate(k):
                        if i==j:continue
                        r['ordered_pair_ports']+=1;direct=y0 in adj.get(x,());join=bool(adj.get(x,set())&rev.get(y0,set()));r['prior_direct']+=direct;r['prior_two_edge_join']+=join;r['join_not_direct']+=join and not direct
                        if join and not direct:old_edges.add((x,y0))
                        new.append((x,y0))
                r['spans_new_composed_relation']+=bool(old_edges)
                prior.update(k)
                for x,y0 in new:adj[x].add(y0);rev[y0].add(x)
                peak=max(peak,sum(map(len,adj.values())))
                if e.reset:adj.clear();rev.clear();prior.clear()
            assert not word
    assert len(raw)*2==stops and not P.buf;B=dict(scope='actual authorized raw structured TRAIN input/query only, source-learned grammar arities/typed overlap/prior two-edge composition geometry; no semantic gold or source likelihood',frames=len(raw),events=events,spans=spans,stops=stops,phase_argument_arity_counts=[(p,k,v)for(p,k),v in sorted(role.items())],phase_typed_signatures=[(p,list(k),v)for(p,k),v in sorted(sig.items())],phase_geometry=list(map(dict,C)),peak_unique_typed_edges=peak,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
