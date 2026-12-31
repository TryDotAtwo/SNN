"""Frozen raw TRAIN interface support preflight; no native arithmetic function,
no TEST, no model fit. Exact optimistic synchronous prefix-transducer score.
"""
import json,time,hashlib,collections,math,sys
from collections import Counter,defaultdict
import re
LEX=re.compile(rb'[0-9]+(?:\.[0-9]+)?')
PAD=256
def read_docs(path):
    out=[];h=hashlib.sha256()
    for line in open(path,'rb'):
        j=json.loads(line);a=j['question'].encode();b=j['answer'].encode()
        for x in (a,b):h.update(len(x).to_bytes(8,'little'));h.update(x)
        out.append(a+b'\n'+b)
    return out,h.hexdigest()
def events(D):
    G=defaultdict(list);n=0
    for d in D:
        r=list(LEX.finditer(d))
        for i in range(len(r)-2):
            a,b,c=r[i:i+3];ga=d[a.end():b.start()];gb=d[b.end():c.start()]
            if not ga or not gb or gb[:1]==b'.':continue
            # Raw causal left context only; output lexeme is observed training text.
            prev=d[r[i-1].end() if i else 0:a.start()]
            G[ga,gb].append((a.group(),b.group(),c.group(),prev));n+=1
    return G,n
class Node:
    __slots__=('children','end')
    def __init__(self):self.children={};self.end=Counter()
def edge_input(a,b,i):
    return (a[i] if i<len(a) else PAD,b[i] if i<len(b) else PAD)
def support(rows,rev):
    root=Node();alphabet=set();total_input=0
    for a,b,c,_ in rows:
        if rev:a,b,c=a[::-1],b[::-1],c[::-1]
        n=max(len(a),len(b));node=root;total_input+=n
        for i in range(n):
            x=edge_input(a,b,i);y=c[i] if i<len(c) else PAD
            alphabet.add(x)
            k=(x,y)
            kid=node.children.get(k)
            if kid is None:kid=Node();node.children[k]=kid
            node=kid
        node.end[c[n:]]+=1
    # Exact maximum whole-example matches by any deterministic synchronous
    # transducer with arbitrary #states under this alignment, optional final suffix.
    # No shared-state model stored/fitted; this is a feasibility upper bound.
    ns=0
    def solve(node):
        nonlocal ns
        ns+=1;best_by_input={}
        for (x,y),kid in node.children.items():
            w=solve(kid)
            if w>best_by_input.get(x,0):best_by_input[x]=w
        return max(node.end.values(),default=0)+sum(best_by_input.values())
    return dict(compatible_upper=solve(root),pair_symbols=len(alphabet),observed_steps=total_input,paired_trie_nodes=ns)
def distinct(rows):
    return len({(a,b) for a,b,c,_ in rows})
def evaluate(rows):
    P=defaultdict(Counter);O=Counter()
    for a,b,c,_ in rows:P[a,b][c]+=1;O[c]+=1
    n=len(rows);d=len(P)
    pair_oracle=sum(max(v.values()) for v in P.values())
    literal=max(O.values());copy=max(sum(a==c for a,b,c,_ in rows),sum(b==c for a,b,c,_ in rows))
    f=support(rows,False);r=support(rows,True)
    assert f['compatible_upper']<=pair_oracle and r['compatible_upper']<=pair_oracle
    return dict(rows=n,distinct_input_pairs=d,multi_output_pairs=sum(len(v)>1 for v in P.values()),
      unrestricted_pair_table_upper=pair_oracle,constant_upper=literal,copy_best=copy,forward=f,reverse=r)
def suffix_classes(rows):
    # One representative (shortest suffix) per actual row subset, compact
    # unary path. All causal suffixes included, no hard-coded marker/length.
    # A singleton input-pair subset cannot exhibit reusable operation birth.
    def recurse(R,depth,chosen):
        if distinct(R)<2:return
        yield chosen,R
        while True:
            g=defaultdict(list);end=0
            for z in R:
                prev=z[3]
                if len(prev)<=depth:end+=1
                else:g[prev[-1-depth]].append(z)
            if len(g)==1 and not end:
                x,U=next(iter(g.items()));R=U;depth+=1;chosen=bytes([x])+chosen;continue
            for x,U in g.items():
                if distinct(U)>=2:yield from recurse(U,depth+1,bytes([x])+chosen)
            return
    yield from recurse(rows,0,b'')
def causal_activation_counts(D,records):
    # Count EVERY trigger activation from fully observed adjacent input spans,
    # including longer gaps and end-of-document occurrences. Unlike observed
    # triples, this does not condition on a target numeric beginning next.
    routes=defaultdict(lambda:defaultdict(dict))
    for e in records:
        a,b,c=(bytes.fromhex(e[x]) for x in ('op_hex','bound_hex','left_suffix_hex'))
        routes[a][b][c]=e
        e['causal_activations']=0
    lengths={a:sorted(set(map(len,M))) for a,M in routes.items()}
    suffix_lengths={(a,b):sorted(set(map(len,S))) for a,M in routes.items() for b,S in M.items()}
    for d in D:
        r=list(LEX.finditer(d))
        for i in range(len(r)-1):
            a,b=r[i:i+2];ga=d[a.end():b.start()];M=routes.get(ga)
            if not M:continue
            gap=d[b.end():r[i+2].start() if i+2<len(r) else len(d)]
            prev=d[r[i-1].end() if i else 0:a.start()]
            for k in lengths[ga]:
                if k>len(gap):break
                z=gap[:k];S=M.get(z)
                if S is None:continue
                for l in suffix_lengths[ga,z]:
                    if l>len(prev):break
                    u=prev[-l:] if l else b''
                    e=S.get(u)
                    if e is not None:e['causal_activations']+=1
    assert all(e['causal_activations']>=e['rows'] for e in records)
def run(path):
    t=time.perf_counter();D,dig=read_docs(path);G,T=events(D)
    records=[];base=[];count=0;total_memberships=0
    for (ga,gb),R in G.items():
        if distinct(R)<2:continue
        for s,U in suffix_classes(R):
            e=evaluate(U);e.update(op_hex=ga.hex(),bound_hex=gb.hex(),left_suffix_hex=s.hex())
            count+=1;total_memberships+=len(U)
            records.append(e)
            if not s:base.append(e)
    causal_activation_counts(D,records)
    # Exact decision axes: gross potential beyond literal/copy vs row coverage.
    # Sorting only for compact report, all candidates analyzed.
    def key(e):
        b=max(e['forward']['compatible_upper'],e['reverse']['compatible_upper'])
        return (b-max(e['constant_upper'],e['copy_best']),b,e['distinct_input_pairs'])
    records.sort(key=key,reverse=True);base.sort(key=lambda x:x['rows'],reverse=True)
    exact=[e for e in records if max(e['forward']['compatible_upper'],e['reverse']['compatible_upper'])==e['rows']]
    exact.sort(key=key,reverse=True)
    return dict(docs=len(D),train_tuple_sha=dig,raw_triples=T,raw_gap_groups=len(G),recurrent_gap_groups=len(base),
      recurrent_causal_interfaces=count,total_candidate_memberships=total_memberships,
      interfaces_all_examples_compatible_unbounded_sync_prefix=len(exact),
      top_raw_gap_groups=base[:16],top_potential_over_copy=records[:24],top_all_compatible=exact[:12],
      seconds=time.perf_counter()-t,
      scope='TRAIN only, all raw regex numeric triples, no arithmetic-op correctness filter, exact unbounded synchronous prefix support upper on observed next numeric triple; all causal trigger counts incl longer gaps/end; not fitted shared-state machine or likelihood gain')

# Independent exhaustive finite control: all multisets of 3 rows from two
# prefix-overlapping input pairs and eight possible output spellings.
def independent_controls():
    import itertools
    pool=[(a,b,c,b'') for a,b in ((b'a',b'a'),(b'aa',b'a')) for c in (b'',b'a',b'b',b'aa',b'ab',b'ba',b'bb',b'aaa')]
    n=0
    for rows in itertools.combinations_with_replacement(pool,3):
        for rev in (False,True):
            E=defaultdict(set);T=defaultdict(set);wanted=[]
            for a,b,c,_ in rows:
                if rev:a,b,c=a[::-1],b[::-1],c[::-1]
                l=max(len(a),len(b));p=();edge={}
                for j in range(l):
                    p=p+((a[j] if j<len(a) else PAD,b[j] if j<len(b) else PAD),)
                    y=c[j] if j<len(c) else PAD;E[p].add(y);edge[p]=y
                tail=c[l:];T[p].add(tail);wanted.append((edge,p,tail))
            e=list(E);t=list(T);best=0
            for ee in itertools.product(*(E[k] for k in e)):
                em=dict(zip(e,ee))
                for tt in itertools.product(*(T[k] for k in t)):
                    tm=dict(zip(t,tt))
                    best=max(best,sum(tm[p]==tail and all(em[k]==v for k,v in w.items()) for w,p,tail in wanted))
            assert support(rows,rev)['compatible_upper']==best
            n+=1
    return n

if __name__=='__main__':
    if sys.argv[1]=='check':print(json.dumps({'independent_exhaustive_controls':independent_controls()}))
    else:print(json.dumps(run(sys.argv[1]),sort_keys=True))
