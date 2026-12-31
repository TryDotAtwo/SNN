"""Aggregate-only causal prior representation preflight.
No output words, donor values, or per-example rows are reported.
Select mode2 iff it creates a reached nonzero column on an old
unanchored donor. Literal priority preserves all old one-hot rows, hence
strictly shrinks exact subset-sum ambiguity in that case. No empirical
likelihood or transfer guarantee; source-paid comparison still required.
"""
from pathlib import Path
from collections import defaultdict,Counter
from time import perf_counter
import argparse,json,resource,hashlib
from morphology_raw_prequential import Model
from anchored_lexical_operations import prior_map

def summarize(tokens,lemmas,cp):
    t=perf_counter();L=tuple(lemmas);P=prior_map(Model.read(cp),L,2);I={x:i for i,x in enumerate(L)};A=set();K=set();prev=();runs=updates=0;tokens_known=0
    # Only raw tokens strictly preceding another onset can define a
    # source-scored context row, exactly same causal update as MOA1.
    for y in tokens[:-1]:
        if y in I:A.add(I[y])
        k=P.get(y)
        if k:
            updates+=1
            if k!=prev:prev=k;K.add(k);runs+=1
        if prev:tokens_known+=1
    if not all((i,)in K for i in A):raise AssertionError('identity row preservation')
    C=defaultdict(list)
    for j,S in enumerate(sorted(K)):
        for i in S:C[i].append(j)
    added=set(C)-A;U=set(range(len(L)))-A
    classes=Counter(tuple(C.get(i,()))for i in U)
    z=classes.get((),0)
    return dict(donors=len(L),literal_reachable=len(A),mode2_reachable_keys=len(K),mode2_reached_donors=len(C),newly_exposed=len(added),old_unanchored=len(U),distinct_new_nonzero_column_classes=len(classes)-int(bool(z)),still_zero_columns=z,largest_old_unanchored_class=max(classes.values(),default=0),mode2_key_incidence=sum(map(len,K)),mode2_key_runs=runs,mode2_prior_updates=updates,scored_onsets_with_prior=tokens_known,representation_choice=2 if added else 0,scope='strict additional exact subset-sum distinction only; source likelihood and cost authoritative',seconds=perf_counter()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tokens',required=True);p.add_argument('--train-lemmas',required=True);p.add_argument('--inc',required=True);a=p.parse_args();cp=Path(a.inc).read_bytes();R=summarize(Path(a.tokens).read_bytes().splitlines(),Path(a.train_lemmas).read_bytes().splitlines(),cp);R['cp_sha']=hashlib.sha256(cp).hexdigest();print(json.dumps(R),flush=True)
