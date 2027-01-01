"""Actual input-only causal maximal reusable substring atoms in raw
structured source captures. Candidate support only, not selected semantic
identities, no train answers or heldout. Query compared only to prior
source dictionary (all source fields already observed).
"""
import base64,json,hashlib,time,sys,resource
from pathlib import Path
from collections import Counter,defaultdict
from phase194_joint_local import read_jml
from causal_completed_span import Provider,STOP

def lcp(a,b):
    n=min(len(a),len(b));i=0
    while i<n and a[i]==b[i]:i+=1
    return i

def repeats(words):
    """Complete suffix-tree LCP intervals, exactly left/right maximal
    positive repeated substrings across distinct actual capture records.
    Actual edge boundaries stop extension; no hand-coded text delimiter.
    """
    by=defaultdict(list)
    for i,(ns,w)in enumerate(words):
        for j in range(len(w)):by[ns].append((w[j:],i,j))
    atoms={};inc=defaultdict(set);total=0
    for ns,A in by.items():
        A.sort();stack=[];prev=b''
        for i in range(1,len(A)+1):
            h=lcp(A[i-1][0],A[i][0])if i<len(A)else 0;start=i-1
            while stack and stack[-1][0]>h:
                d,s=stack.pop();start=s;R=A[s:i];ids={j for w,j,p in R}
                if len(ids)<2:continue
                left={words[j][1][p-1]if p else None for w,j,p in R};right={w[d]if d<len(w)else None for w,j,p in R}
                if len(left)==1 and None not in left or len(right)==1 and None not in right:continue
                a=(ns,R[0][0][:d]);assert a not in atoms;atoms[a]=tuple((j,p)for w,j,p in R);total+=len(R)
                for j in ids:inc[j].add(a)
            if h and (not stack or stack[-1][0]<h):stack.append((h,start))
    return atoms,inc,total

def main(sec,out):
    t=time.monotonic();m=json.loads(Path('prontoqa_train_metadata.json').read_text());z=Path('prontoqa_train_inputs.jsonl').read_bytes();assert hashlib.sha256(z).hexdigest()==m['input_sha256'];raw=tuple(tuple(base64.b64decode(r[k],validate=True)for k in ('source','query'))for r in map(json.loads,z.splitlines()));A=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes())[2];P=Provider(A.G,2);H=Counter();peak=Counter();hist=Counter();n=events=0
    for s,q in raw:
        if time.monotonic()-t>sec:raise TimeoutError('actual source geometry deadline')
        words=[];ports=[];queries=[]
        for phase,v in enumerate((s,q)):
            for y in (*v,STOP):
                events+=1;e=P.push(y)
                if e is None:continue
                k=tuple(zip(A.G.templates[e.template].namespaces,e.arguments))
                if phase==0:
                    J=tuple(range(len(words),len(words)+len(k)));words.extend(k);ports.append(J)
                else:queries.append(k)
        atoms,inc,c=repeats(words);H['atoms']+=len(atoms);H['atom_occurrences']+=c;H['capture_records']+=len(words);H['capture_records_with_repeat']+=len(inc);hist.update(len(w)for _,w in atoms);peak['atoms']=max(peak['atoms'],len(atoms));peak['atoms_per_capture']=max(peak['atoms_per_capture'],max(map(len,inc.values()),default=0))
        adj=defaultdict(set);rev=defaultdict(set)
        for J in ports:
            for j in J:
                for k in J:
                    if j==k:continue
                    for a in inc.get(j,()):
                        for b in inc.get(k,()):adj[a].add(b);rev[b].add(a)
        for k in queries:
            Q=tuple({(ns,w)for ns,w in atoms if ns==x and w in v}for x,v in k);H['query_arg_occurrences']+=len(Q);H['query_arg_with_prior_repeat']+=sum(map(bool,Q));H['query_all_args_with_prior_repeat']+=bool(Q)and all(Q);H['query_candidate_keys']+=sum(map(len,Q));peak['query_candidates_one_arg']=max(peak['query_candidates_one_arg'],max(map(len,Q),default=0));direct=join=novel=0
            for i,X in enumerate(Q):
                for j,Y in enumerate(Q):
                    if i==j:continue
                    for a in X:
                        for b in Y:
                            e=b in adj.get(a,());f=bool(adj.get(a,set())&rev.get(b,set()));direct+=e;join+=f;novel+=f and not e
            H['query_direct_candidate_pairs']+=direct;H['query_two_edge_candidates']+=join;H['query_novel_composed_candidates']+=novel;H['query_with_novel_composed_candidate']+=bool(novel)
        peak['source_edges']=max(peak['source_edges'],sum(map(len,adj.values())));n+=1
    assert n==len(raw)and P.fields==2*n;B=dict(scope='actual source-only maximal repeat candidate atoms from prior raw source captures, all genuine repeated contiguous substrings at suffix-tree maximal boundaries, query candidate typed relation support overapprox; not semantic labels or likelihood',frames=n,events=events,totals=dict(H),peak=dict(peak),atom_length_histogram=sorted(hist.items()),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
