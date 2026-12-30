"""Input-derived support upper bound for any guarded-copy architecture over previously CLOSED spans.
No fit/replay, no hidden graph, no development/final factorial or official CLUTRR test.
Coverage is only potential; nonempty coverage does not certify a feasible trained program.
"""
import json,sys,time,math
from collections import Counter
import factorbench as f
import clutrr_driver as cl
def current(prefix,D):
    closed=set();start=0
    for i,x in enumerate(prefix):
        if x in D:
            if i>start:closed.add(prefix[start:i])
            start=i+1
    return closed,prefix[start:]
def gamma(closed,partial):
    return {s[len(partial)] for s in closed if len(s)>len(partial) and s.startswith(partial)}
def inspect(documents,D):
    # Each yields (prompt, iterable admissible candidate raw answers); features of targets
    # only for conditional support EVALUATION after fitting, never to acquire W/R program.
    out=Counter(); active_inst=0
    for p,opts in documents:
        closed,u=current(p,D);G=gamma(closed,u);out['prompts']+=1;out['any_possible_at_first']+=bool(G)
        # This computes a structural statement from the prefix ALONE, plus candidate delimiter
        # inclusion. The nested-prefix lemma avoids unnecessary reachability searches.
        if not G and all(not any(x in D for x in a) for a in opts):
            out['all_branches_forced_background_for_entire_answer']+=1
            out['paths']+=len(opts);out['path_steps']+=sum(map(len,opts));continue
        any_here=False
        for a in opts:
            B=closed.copy();v=u;out['paths']+=1
            for x in a:
                G0=gamma(B,v);out['path_steps']+=1;out['any_possible_steps']+=bool(G0)
                out['candidate_byte_copyable_steps']+=x in G0;any_here|=bool(G0)
                if x in D:
                    if v:B.add(v)
                    v=b''
                else:v+=bytes([x])
        if not any_here:out['all_branches_forced_background_for_entire_answer']+=1
    return dict(out)
def main():
    t=time.perf_counter()
    qs=[f.group('train',j,n=2) for j in range(327)];items=[(e.p,e.aa) for q in qs for e in q]
    masks=sorted(set(b''.join(e.raw for q in qs for e in q)))
    profiles={}
    for D in [[b] for b in masks]+[[b for b in masks if bytes([b]).isspace()]]:
        profiles[','.join(map(str,D))]=inspect(items,set(D))
    a,am=cl.get('train');v,vm=cl.get('validation');labels=sorted({y for p,y in a});assert all(32 not in lbl for lbl in labels)
    c={split:inspect([(p,labels) for p,y in lst],{32}) for split,lst in [('train',a),('previously_inspected_validation',v)]}
    print(json.dumps(dict(data='No new evaluator examples beyond earlier CLUTRR validation or factor TRAIN.',
        factor_train_masks=profiles,registered_space_mask_summary=profiles['32'],clutrr_registered_space_mask=c,
        source_train=am,source_validation=vm,seconds=time.perf_counter()-t),indent=2))
if __name__=='__main__':main()
