"""Raw decTest source interface discovery (TRAIN only).
No Decimal parser/semantics. Generic whitespace token suffix invocation
key + one or more operand strings + recurring punctuation separator.
Context memory only literal two-token assignment lines key: value.
"""
import gzip,json,base64,hashlib,re,time,math
from collections import Counter,defaultdict
PATH='dectest_v262/train_docs.json.gz'
DIGEST='15dd1224d3ad865ca960dedade36e650311e287b80dd8166535274aa0db50109'
TOK=re.compile(rb'\S+')
WHITE=set(b' \t\r\n\f\v')
def read():
    D=[base64.b64decode(x) for x in json.load(gzip.open(PATH,'rt'))['docs_base64']]
    h=hashlib.sha256()
    for d in D:h.update(len(d).to_bytes(8,'little'));h.update(d)
    assert len(D)==52 and sum(map(len,D))==1759519 and h.hexdigest()==DIGEST
    return D
def punct(x):return bool(x) and all(not(48<=a<=57 or 65<=a<=90 or 97<=a<=122 or a==95) for a in x)
def trace(D,bound=None):
    for di,d in enumerate(D):
        context={};offset=0
        for line in d.splitlines(keepends=True):
            T=list(TOK.finditer(line));V=[m.group() for m in T]
            # candidate literal context memory; no interpretation of keys.
            if len(V)==2 and V[0].endswith(b':'):
                context[V[0]]=V[1]
            for j,m in enumerate(T):
                b=m.group()
                if j<2 or (b!=bound if bound is not None else not punct(b)):continue
                q=m.end()
                # Causal activation after one observed horizontal whitespace.
                if q>=len(line) or line[q] not in b' \t':continue
                p=q+1;e=p
                while e<len(line) and line[e] not in WHITE:e+=1
                y=line[p:e];mark=line[e] if e<len(line) else None
                # All candidate source keys at preceding raw token
                # positions with one or more suffix operand strings.
                for i in range(j-1):
                    k=V[i];args=tuple(V[i+1:j]);yield (b,k,len(args),line[q]),(di,offset+p,offset+e+(mark is not None),args,y,mark,tuple(sorted(context.items())))
            offset+=len(line)
        assert offset==len(d)
def run():
    t=time.perf_counter();D=read();G=defaultdict(list);bound=Counter();seen=defaultdict(set)
    for key,event in trace(D):
        G[key].append(event);bound[key[0]]+=1;seen[key[0]].add((event[0],event[1]))
    # choose structurally recurring punctuation by distinct causal
    # activation coverage among every repeated possible invocation key.
    cand=[];summary=defaultdict(Counter)
    for k,E in G.items():
        xs={e[3] for e in E};ys={e[4] for e in E}
        if len(xs)<2 or len(ys)<2:continue
        summary[k[0]]['groups']+=1;summary[k[0]]['activations_with_keys']+=len(E)
        # raw tuple conflicts and context sensitivity, no known operation.
        M=defaultdict(Counter);M2=defaultdict(Counter)
        for di,p,e,x,y,m,c in E:M[x][y]+=1;M2[x,c][y]+=1
        err=sum(sum(v.values())-max(v.values()) for v in M.values())
        err2=sum(sum(v.values())-max(v.values()) for v in M2.values())
        alph=set(a for x in xs for v in x for a in v);out=set(a for y in ys for a in y)
        cand.append((k,dict(events=len(E),distinct_operands=len(xs),distinct_outputs=len(ys),
            tuple_modal_error=err,tuple_context_modal_error=err2,contexts=len({e[6] for e in E}),
            source_docs=len({e[0] for e in E}),input_alphabet=len(alph),output_alphabet=len(out),
            max_input_len=max(max(map(len,x)) for x in xs),max_output_len=max(map(len,ys)),
            empty_output=sum(not e[4] for e in E),delimiter_bytes=dict(Counter(e[5] for e in E)),prefix_keys=len(set(z for e in E for z,v in e[6])))))
    B=sorted(((b,len(seen[b]),dict(summary[b])) for b in seen),key=lambda x:(-x[1],x[0]))
    selected=B[0][0]
    T=sorted(((k,v) for k,v in cand if k[0]==selected),key=lambda x:(-x[1]['events'],x[0]))
    return dict(train_digest=DIGEST,docs=len(D),bytes=sum(map(len,D)),delimiter_candidates=[dict(raw=b.hex(),causal_activations=n,summary=s) for b,n,s in B[:20]],
        selected_by_most_causal_activations=selected.hex(),eligible_groups_all=len(cand),eligible_groups_selected=len(T),
        leading_source_keys=[dict(key=[b.hex() if isinstance(b,bytes) else b for b in k],**v) for k,v in T[:60]],
        wall_s=time.perf_counter()-t,scope='Raw TRAIN only; generic whitespace-token punctuation/source suffix schema; no Decimal semantics, no file names or reserved data.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
