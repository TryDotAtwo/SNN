#!/usr/bin/env python3
from sympy_traces import *
import time
def collect(archive,kind):
    D=collections.defaultdict(list)
    for side,path,line,b,rr,st in iter_docs(archive,kind):
        D[side].append((path,line,b,rr))
    return D
def cap(rows,limit):
    out=[];n=0
    for row in sorted(rows,key=lambda z:sha(z[2])):
        if n+len(row[2])>limit:continue
        out.append(row);n+=len(row[2])
    return out
def compare(tr,ev):
    A=collections.Counter();AO=collections.Counter();E=set();shapes=set();source=set();wants=set()
    trraw=[b for _,_,b,_ in tr]
    for _,_,_,rr in tr:
        for r in rr:
            if not r['strict']:continue
            wants.add(r['want']);source.add(r['source'])
            if s:=r['syntax']:
                A.update(s['ops']);E.update(s['edges']);shapes.add(s['shape'])
                if s['depth']==1 and len(s['ops'])==1:AO[s['ops'][0]]+=1
    q=collections.Counter();docs=set();optypes=set()
    for path,line,b,rr in ev:
        for r in rr:
            if not r['strict']:continue
            q['strict']+=1
            s=r['syntax']
            if not s or s['depth']<2:continue
            q['nested']+=1
            if not all(AO[x] for x in s['ops']):continue
            q['all_ops_atomic_seen']+=1
            if not set(s['edges'])-E:continue
            q['new_nested_pair']+=1
            if r['source'] in source or s['shape'] in shapes:continue
            q['new_source_shape']+=1
            if r['want'] in wants or r['raw_want'] in r['prefix']:continue
            q['novel_exact_output_and_raw_prefix']+=1
            if len(r['raw_want'].splitlines())!=1 or not r['raw_want'].endswith('\n'):continue
            q['single_lf_line']+=1
            # More permissive literal archive baseline: strip only line ends
            # and outer indentation from target, then any training/raw prefix
            # substring qualifies for possible exact content copying. Raw
            # model itself never receives this evaluator-only diagnostic.
            target=r['want'].strip().encode('utf-8',errors='surrogatepass')
            if not target or target in r['prefix'].encode('utf-8',errors='surrogatepass') or any(target in d for d in trraw):continue
            q['single_lf_no_literal_anywhere']+=1;docs.add((path,line));optypes.update(s['ops'])
    return dict(train_docs=len(tr),train_bytes=sum(map(len,trraw)),diag_docs=len(ev),diag_bytes=sum(len(b) for _,_,b,_ in ev),atomic_types=len(AO),nested_types=len(E),counts=dict(q),strict_single_noliteral_docs=len(docs),strict_single_noliteral_operator_types=len(optypes),train_digest=digest(trraw),diag_digest=digest([b for _,_,b,_ in ev]))
if __name__=='__main__':
    archive=sys.argv[1];kind=sys.argv[2];t=time.perf_counter();D=collect(archive,kind)
    B=[(65536,65536),(262144,65536),(262144,262144),('full','full')]
    R={}
    for tr,ev in B:
        a=D['train'] if tr=='full' else cap(D['train'],tr)
        b=D['diag'] if ev=='full' else cap(D['diag'],ev)
        R[f'{tr}/{ev}']=compare(a,b)
    print(json.dumps(dict(kind=kind,frontier=R,wall_s=time.perf_counter()-t),indent=2))
