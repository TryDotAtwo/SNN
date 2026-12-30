"""TRAIN-only support / route / hit audit for the frozen two-delimiter relational head.
Inputs: original factor checkpoint (rows), supplementary architecture checkpoint list [1].head.
No fit, model revision, development, or final access. Untouched additional answer directions.
"""
import collections,json,math,sys,time
import factorfit as z
import raw_relations as r
def scope(p,ds):
    S=set();i=0
    for j,b in enumerate(p):
        if b in ds:
            if j>i:S.add(p[i:j])
            i=j+1
    return S,p[i:]
def audit(cp,sup):
    qs=z.groups('train',2,65536);head=sup[1]['head'];wb=z.WB(cp['rows'])
    assert z.digest(qs)==sup[1]['train_hash']
    result={};t=time.perf_counter()
    for name,op in [('original',cp['relation']),('supplementary',head)]:
        c=collections.Counter();delta=[];ds=set(op['op']['delimiters'])
        for q in qs:
            for e in q:
                S0,p0=scope(e.p,ds)
                for a in e.aa:
                    K=r.RawRelations(op['op']);state=K.initial()
                    prev=prevprev=256
                    for b in e.p:
                        state=K.transitions(state,b,(prev,prevprev))[0][0];prevprev,prev=prev,b
                    S=set(S0);pref=p0;exposed=0
                    for b in a:
                        possible={s[len(pref)] for s in S if len(s)>len(pref) and s.startswith(pref)}
                        pred=K.emission_byte(state)
                        assert pred is None or pred in possible
                        for prefix in (('all_branches_', 'gold_branch_') if a==e.y else ('all_branches_',)):
                            c[prefix+'bytes']+=1;c[prefix+'any_possible']+=bool(possible);c[prefix+'correct_byte_possible']+=b in possible;c[prefix+'routed']+=pred is not None;c[prefix+'correct_byte_routed']+=pred==b
                        exposed+=pred is not None
                        state=K.transitions(state,b,(prev,prevprev))[0][0];prevprev,prev=prev,b
                        if b in ds:
                            if pref:S.add(pref)
                            pref=b''
                        else:pref+=bytes([b])
                    c['exposed_branches']+=exposed>0
                    if a==e.y:c['exposed_gold']+=exposed>0
        result[name]=dict(head=op,support=dict(c),quality=z.run(op,wb,qs))
    print(json.dumps(dict(train_only=True,input_digest=z.digest(qs),results=result,time_s=time.perf_counter()-t),indent=2))
if __name__=='__main__':audit(json.load(open(sys.argv[1])),json.load(open(sys.argv[2])))