"""Multi-variable typed equality/copy-program structural screen.
Whole raw LF-adjacent records, no AST/API/doctest markers, no execution.
Fresh deterministic inner FIT. Candidate token classes are declared
generic byte-lexer prior; variable/literal/equality classes learned.
"""
import re,json,base64,hashlib,time
from collections import defaultdict,Counter
PAT=re.compile(rb'[A-Za-z_][A-Za-z_0-9]*|[0-9]+(?:\.[0-9]+)?|[ \t]+|[\x80-\xff]+|.',re.DOTALL)
PATH='critic_traces.dIJH4S/sympy_docstrings_train.json'
def toks(x):
    out=[]
    for m in PAT.finditer(x):
        v=m.group();c=v[0]
        t=1 if 65<=c<=90 or 97<=c<=122 or c==95 else 2 if 48<=c<=57 else 3 if c>=128 else 0
        out.append((t,v))
    assert b''.join(v for t,v in out)==x
    return tuple(out)
def source(x):
    D={};V=[];s=[]
    for t,v in toks(x):
        if not t:s.append((0,v));continue
        k=(t,v)
        if k not in D:D[k]=len(V);V.append(v)
        s.append((t,D[k]))
    return tuple(s),tuple(V),D
def program(y,D):
    out=[]
    for t,v in toks(y):
        if t and (t,v) in D:out.append((1,D[t,v]))
        elif out and out[-1][0]==0:out[-1]=(0,out[-1][1]+v)
        else:out.append((0,v))
    return tuple(out)
def normalize(P,const):
    out=[]
    for t,v in P:
        if t and v in const:t,v=0,const[v]
        if not t and out and not out[-1][0]:out[-1]=(0,out[-1][1]+v)
        else:out.append((t,v))
    return tuple(out)
def independent(V,refs):
    # At least one pair has same first value with different second (or
    # converse), direct evidence of variation beyond one tied value.
    R=list(refs)
    for i,a in enumerate(R):
        for b in R[i+1:]:
            p=defaultdict(set);q=defaultdict(set)
            for row in V:p[row[a]].add(row[b]);q[row[b]].add(row[a])
            if any(len(x)>1 for x in p.values()) or any(len(x)>1 for x in q.values()):return True
    return False
def readfit():
    ds=[base64.b64decode(x) for x in json.load(open(PATH))['docs_base64']]
    h=hashlib.sha256()
    for d in ds:h.update(len(d).to_bytes(8,'little'));h.update(d)
    assert h.hexdigest()=='ebc2e21a3d9f2abe08ea22b908facd7e386de6d905ec59073f31564a5dacfa5a'
    D=[d for d in ds if int.from_bytes(hashlib.sha256(b'native-symbolic-v1'+d).digest()[:8],'big')%5!=0]
    H=hashlib.sha256()
    for d in D:H.update(len(d).to_bytes(8,'little'));H.update(d)
    return D,H.hexdigest(),len(ds)-len(D)
def groups(D):
    G=defaultdict(lambda:defaultdict(set));N=0;U=set()
    for d in D:
        R=d.split(b'\n')
        for i in range(len(R)-2):
            x,y=R[i],R[i+1];N+=1
            if not x or not y:continue
            S,V,K=source(x);P=program(y,K)
            if not any(t for t,v in P):continue
            G[S][P].add(V);U.add(x)
    return G,N,len(U)
def candidates(G):
    C=set();stats=Counter();support=Counter();best={}
    for S,X in G.items():
        for P,V in X.items():
            if len(V)<2:continue
            v0=next(iter(V));fixed={i:v for i,v in enumerate(v0) if all(w[i]==v for w in V)}
            out=normalize(P,fixed);R={v for t,v in out if t}
            if not R:continue
            k=(S,tuple(sorted(fixed.items())),out);C.add(k)
            n=len(R);stats[n]+=1;support[n]+=len(V);best[n]=max(best.get(n,0),len(V))
            if n>=2 and independent(V,R):stats['independent_multi']+=1;support['independent_multi']+=len(V)
    return C,dict(stats),dict(support),best
def run():
    t=time.perf_counter();D,d,held=readfit();G,N,U=groups(D);C,stats,sup,best=candidates(G)
    return dict(fit_docs=len(D),fit_bytes=sum(map(len,D)),fit_digest=d,conditional_docs_count=held,
        raw_complete_adjacent_rows=N,source_rows_with_copy_candidate=U,source_skeletons=len(G),
        abstract_program_groups=sum(map(len,G.values())),candidate_rules=len(C),varying_referenced_class_counts={str(k):v for k,v in stats.items()},
        hit_distinct_source_tuple_support={str(k):v for k,v in sup.items()},max_group_support={str(k):v for k,v in best.items()},
        wall_s=time.perf_counter()-t,scope='Fresh SymPy TRAIN inner FIT only, no conditional partition score; raw lexical typed equality/multi-copy candidate generation, no likelihood or fit, no known arithmetic/API.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
