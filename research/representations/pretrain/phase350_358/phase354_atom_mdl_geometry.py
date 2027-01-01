"""Exact source-context lossless atom/literal segmentation of raw captures.
All maximal repeated source substrings offered, exact physical byte code
selects their nonoverlapping use, no arbitrary length/word threshold.
Only observed input/query strings; descriptor support, not likelihood.
"""
import base64,json,hashlib,time,sys,resource
from pathlib import Path
from collections import Counter,defaultdict
from causal_completed_span import Provider,STOP
from phase194_joint_local import read_jml
from phase353_maximal_repeat_geometry import repeats
from causal_native_package import u,blob,Reader

def pack(w,atoms,ns):
    A=tuple((i,a)for i,(t,a)in enumerate(atoms)if t==ns);n=len(w);D=[None]*(n+1);D[n]=(0,b'',())
    for i in range(n-1,-1,-1):
        B=None
        def put(q,z,k):
            nonlocal B
            m,w0,J=D[q];r=(len(z)+m,z+w0,k+J)
            if B is None or r[:2]<B[:2]:B=r
        for j in range(i+1,n+1):put(j,b'\0'+blob(w[i:j]),())
        for j,a in A:
            if w.startswith(a,i):put(i+len(a),b'\1'+u(j),(j,))
        D[i]=B
    z=D[0][1]if n else b'';R=Reader(z);V=[];J=[]
    while R.i<len(R.z):
        k=R.raw(1)
        if k==b'\0':V.append(R.blob())
        elif k==b'\1':
            j=R.uint();t,a=atoms[j];assert t==ns;V.append(a);J.append(j)
        else:raise ArithmeticError('actual physical descriptor')
    assert b''.join(V)==w and tuple(J)==D[0][2];return len(z),tuple(J)

def main(sec,out):
    t=time.monotonic();meta=json.loads(Path('prontoqa_train_metadata.json').read_text());z=Path('prontoqa_train_inputs.jsonl').read_bytes();assert hashlib.sha256(z).hexdigest()==meta['input_sha256'];raw=tuple(tuple(base64.b64decode(r[k],validate=True)for k in ('source','query'))for r in map(json.loads,z.splitlines()));A=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes())[2];P=Provider(A.G,2);H=Counter();peak=Counter();lengths=Counter();n=0
    for s,q in raw:
        if time.monotonic()-t>sec:raise TimeoutError('actual source descriptor acquisition deadline')
        words=[];ports=[];queries=[]
        for phase,v in enumerate((s,q)):
            for y in (*v,STOP):
                e=P.push(y)
                if e is None:continue
                k=tuple(zip(A.G.templates[e.template].namespaces,e.arguments))
                if phase==0:J=tuple(range(len(words),len(words)+len(k)));words.extend(k);ports.append(J)
                else:queries.append(k)
        atoms,inc,_=repeats(words);K=tuple(sorted(atoms,key=lambda w:(-len(atoms[w]),w)));selected=[];used=set();H['offered_atoms']+=len(K)
        for ns,w in words:
            c,J=pack(w,K,ns);base=len(b'\0'+blob(w))if w else 0;assert c<=base;H['source_literal_bytes']+=base;H['source_reference_bytes']+=c;H['source_capture_with_atom']+=bool(J);selected.append(J);used.update(J)
        H['selected_source_atoms']+=len(used);lengths.update(len(K[j][1])for j in used);peak['source_selected_atoms']=max(peak['source_selected_atoms'],len(used));adj=defaultdict(set);rev=defaultdict(set)
        for J in ports:
            for i in J:
                for j in J:
                    if i==j:continue
                    for a in selected[i]:
                        for b in selected[j]:adj[a].add(b);rev[b].add(a)
        # Query uses ONLY source selected dictionary, canonical first
        # rebuild from actual observed source; no query-derived atom.
        L=tuple(K[j]for j in sorted(used));idx=tuple(sorted(used));
        for Q0 in queries:
            Q=[]
            for ns,w in Q0:
                c,J=pack(w,L,ns);J=tuple(idx[j]for j in J);base=len(b'\0'+blob(w))if w else 0;assert c<=base;H['query_literal_bytes']+=base;H['query_reference_bytes']+=c;H['query_args']+=1;H['query_arg_with_selected_atom']+=bool(J);Q.append(J)
            H['query_all_args_with_selected_atom']+=bool(Q)and all(Q);novel=direct=join=0
            for i,X in enumerate(Q):
                for j,Y in enumerate(Q):
                    if i==j:continue
                    for a in X:
                        for b in Y:
                            d=b in adj.get(a,());f=bool(adj.get(a,set())&rev.get(b,set()));direct+=d;join+=f;novel+=f and not d
            H['query_direct_selected_pairs']+=direct;H['query_two_edge_selected_pairs']+=join;H['query_novel_composed_selected_pairs']+=novel;H['query_with_novel_composed_selected_pair']+=bool(novel)
        peak['source_edges']=max(peak['source_edges'],sum(map(len,adj.values())));n+=1
    B=dict(scope='actual same structured raw TRAIN source max-repeat dictionary from completed observed source, exact physical atom/literal nonoverlap capture factorization, query replay only selected source atoms; geometry/conditional descriptor saving, not generative score or semantic labels',frames=n,totals=dict(H),peak=dict(peak),selected_atom_length_histogram=sorted(lengths.items()),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
