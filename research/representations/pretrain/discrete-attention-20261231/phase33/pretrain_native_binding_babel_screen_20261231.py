"""FIT-only structural support screen for source/target byte pairs.
No parser/compiler, no semantic language labels. Token geometry and mandatory
alignment defined solely as least unit edits of opaque run types. Diagnostic
only, NOT causal model scores or selected target-conditioned evaluation rows.
"""
from collections import Counter,defaultdict
import re,base64,json,hashlib,sys

RUN=re.compile(rb'[A-Za-z0-9_$]+|[ \t\r\n\v\f]+|[\s\S]')
WORD=re.compile(rb'[A-Za-z_$][A-Za-z0-9_$]*')
NUM=re.compile(rb'[0-9]+')
SPACE=re.compile(rb'[ \t\r\n\v\f]+')
def toks(x):
    T=tuple(RUN.findall(x))
    assert b''.join(T)==x
    return tuple(t for t in T if not SPACE.fullmatch(t))
def shape(t):
    if WORD.fullmatch(t):return (0,b'')
    if NUM.fullmatch(t):return (1,b'')
    return (2,t)
def mandatory(X,Y):
    x=list(map(shape,X));y=list(map(shape,Y));n=len(x);m=len(y)
    if x==y:return 0,1,tuple((i,i) for i in range(n))
    inf=n+m+1
    d=[[inf]*(m+1) for _ in range(n+1)];w=[[0]*(m+1) for _ in range(n+1)];d[0][0]=0;w[0][0]=1
    for i in range(n+1):
        for j in range(m+1):
            if i==j==0:continue
            C=[]
            if i:C.append((d[i-1][j]+1,w[i-1][j]))
            if j:C.append((d[i][j-1]+1,w[i][j-1]))
            if i and j:C.append((d[i-1][j-1]+(x[i-1]!=y[j-1]),w[i-1][j-1]))
            d[i][j]=min(a for a,b in C);w[i][j]=sum(b for a,b in C if a==d[i][j])
    z=[[inf]*(m+1) for _ in range(n+1)];v=[[0]*(m+1) for _ in range(n+1)];z[n][m]=0;v[n][m]=1
    for i in range(n,-1,-1):
        for j in range(m,-1,-1):
            if i==n and j==m:continue
            C=[]
            if i<n:C.append((z[i+1][j]+1,v[i+1][j]))
            if j<m:C.append((z[i][j+1]+1,v[i][j+1]))
            if i<n and j<m:C.append((z[i+1][j+1]+(x[i]!=y[j]),v[i+1][j+1]))
            z[i][j]=min(a for a,b in C);v[i][j]=sum(b for a,b in C if a==z[i][j])
    assert z[0][0]==d[n][m] and v[0][0]==w[n][m]
    M=[]
    for i in range(n):
        for j in range(m):
            if x[i]==y[j] and d[i][j]+z[i+1][j+1]==d[n][m] and w[i][j]*v[i+1][j+1]==w[n][m]:M.append((i,j))
    return d[n][m],w[n][m],tuple(M)
def affixes(x,y):
    out=[]
    if len(y)>len(x):
        for i in range(len(y)-len(x)+1):
            if y[i:i+len(x)]==x:out.append(('add',y[:i],y[i+len(x):]))
    if len(x)>len(y):
        for i in range(len(x)-len(y)+1):
            if x[i:i+len(y)]==y:out.append(('strip',x[:i],x[i+len(y):]))
    return tuple(out)
def screen(D):
    C=Counter();pair_docs=defaultdict(set);source_docs=defaultdict(set);A=defaultdict(lambda:[set(),set()]);R=[];allmaps=defaultdict(Counter)
    for k,(rawx,rawy) in enumerate(D):
        X=toks(rawx);Y=toks(rawy);C['pairs']+=1;C['source_bytes']+=len(rawx);C['target_bytes']+=len(rawy)
        D0,W,M=mandatory(X,Y);C['shape_edit_total']+=D0;C['shape_identical']+=D0==0;C['unique_min_alignments']+=W==1
        I=defaultdict(list);J={i:j for i,j in M}
        for i,x in enumerate(X):
            if WORD.fullmatch(x):I[x].append(i);source_docs[x].add(k);C['word_occurrences']+=1
        uses=defaultdict(set);changed=[]
        for x,idx in I.items():
            al=[Y[J[i]] for i in idx if i in J and WORD.fullmatch(Y[J[i]])]
            C['mandatory_word_occurrences']+=len(al)
            if len(al)<len(idx):continue
            C['fully_aligned_word_identities']+=1;U=set(al)
            if len(U)>1:
                C['source_identity_conflicts']+=1
                C['repeated_changed_subgroup_conflict']+=any(y!=x and al.count(y)>1 for y in U);continue
            y=al[0];uses[y].add(x);allmaps[x][y]+=1
            if x==y:continue
            C['changed_fully_aligned_word_identities']+=1;C['changed_fully_aligned_word_occurrences']+=len(idx);pair_docs[x,y].add(k)
            f=affixes(x,y)
            if f:
                C['changed_affix_identities']+=1
                for a in f:A[a][0].add(x);A[a][1].add(k)
            if len(idx)>1:
                C['changed_repeated_identity_groups']+=1;C['changed_repeated_occurrences']+=len(idx)
                if f:C['changed_repeated_affix_groups']+=1
                changed.append((x,y,len(idx),f))
                R.append((k,x,y,len(idx),f))
        C['output_collision_groups']+=sum(len(u)>1 for u in uses.values())
        C['docs_with_repeated_changed_group']+=bool(changed)
        if D0==0:
            M0={};ok=True;Yseen={}
            for x,y in zip(X,Y):
                if not WORD.fullmatch(x):continue
                if x in M0 and M0[x]!=y or y in Yseen and Yseen[y]!=x:ok=False
                M0[x]=y;Yseen[y]=x
            C['shape_identical_global_injection']+=ok
            C['shape_identical_injection_changed']+=ok and any(x!=y for x,y in M0.items())
            C['shape_identical_injection_repeated_change']+=ok and bool(changed)
    # Leave-one-pair fixed lexical lookup vs source-identity-general affix
    # diagnostics, not target-dependent lookups at inference or model metrics.
    # Exact pair repeat status is a stronger oracle than most lexical lookup.
    for k,x,y,n,f in R:
        C['repeated_group_literal_pair_in_other_docs']+=len(pair_docs[x,y])>1
        C['repeated_group_source_identity_other_docs']+=len(source_docs[x])>1
        C['repeated_group_novel_source_identity']+=len(source_docs[x])==1
        C['repeated_group_shared_affix_distinct_identity']+=any(len(A[a][0]-{x})>0 and len(A[a][1]-{k})>0 for a in f)
        C['repeated_group_no_literal_repeat_no_affix']+=len(pair_docs[x,y])==1 and not f
    out={'counts':dict(C),'unique_changed_pairs':len(pair_docs),'unique_changed_source_identities':len({x for x,y in pair_docs}),
         'affix_forms':len(A),'affix_shared_forms':sum(len(v[0])>1 and len(v[1])>1 for v in A.values()),
         'repeated_no_literal_no_affix_docs':len({k for k,x,y,n,f in R if len(pair_docs[x,y])==1 and not f}),
         'top_form_supports':sorted([(len(v[0]),len(v[1]),a[0],a[1].hex(),a[2].hex()) for a,v in A.items()],reverse=True)[:8]}
    return out
def load(path):
    q=json.load(open(path))
    # actual loader ABI must be bound by caller, never scan reserve.
    return [(base64.b64decode(r['source_base64']),base64.b64decode(r['target_base64'])) for r in q['records']]
if __name__=='__main__':
    print(json.dumps(screen(load(sys.argv[1])),sort_keys=True))
