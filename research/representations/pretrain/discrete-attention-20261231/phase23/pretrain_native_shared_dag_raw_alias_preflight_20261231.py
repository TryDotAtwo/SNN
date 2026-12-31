"""Raw causal alias-support preflight on the exact invocation nested FIT.
No arithmetic semantics, no target answer, no heldout row scoring or fit.
A matching value is NOT established provenance; report conditional pointer
identifiability separately from ambiguous source identity.
"""
from collections import Counter,defaultdict
import hashlib,json,time
from invocation_raw import expression_rows,partition,Native,LEX
from native_em import split,nested
from gsm_raw_arithmetic import docload

def run():
    F=Native.load(open('learned_native_fst.bin','rb').read())
    assert F.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    # Only root's exact nested FIT; other TRAIN rows used solely for
    # deterministic partition predicate, never parsed or scored.
    D=[d for d in docload('gsm8k_train.jsonl') if split(d)!=0 and nested(d)!=0 and partition(d)!=0]
    h=hashlib.sha256();C=Counter();groups=Counter();docs=Counter();refcounts=Counter();subgroups=Counter();arity=Counter()
    start=time.perf_counter()
    for di,d in enumerate(D):
        h.update(len(d).to_bytes(8,'little'));h.update(d)
        M=list(LEX.finditer(d));R=sorted(expression_rows(d,F),key=lambda x:(x[0],x[1]))
        arity.update(len(x[2]) for x in R)
        result_by_span={};all_ev={}
        # A completed observed result field starts exactly after learned
        # boundary and ends at learned marker. No numeric calculation.
        for j,(p,e,w,g,prior,b) in enumerate(R):
            m=LEX.match(d,e)
            if m is not None and m.end()<len(d) and d[m.end()]==F.marker:
                key=(m.start(),m.end())
                result_by_span.setdefault(key,[]).append((j,m.group(),m.end()+1))
                all_ev[j]=(m.group(),m.end()+1,key)
                C['complete_result_fields']+=1
        exprdocs=set();uses=defaultdict(list);strict_uses=defaultdict(list)
        for j,(p,e,w,g,prior,b) in enumerate(R):
            C['invocations']+=1;C['operand_slots']+=len(w)
            H=defaultdict(list)
            for m in M:
                if m.end()>p:break
                H[m.group()].append((m.start(),m.end()))
            assert tuple(m.group() for m in M if m.end()<=p)==prior
            selected={};status={}
            has_calc=False;has_strict=False
            for a,n in Counter(w).items():
                raw=H[a]
                ids={ej for span in raw for ej,v,end in result_by_span.get(span,()) if end<=p and ej!=j}
                if not ids:typ='no_prior_calc'
                elif len(ids)>1:typ='multiple_prior_calc_results'
                elif len(raw)==1:typ='unique_prior_numeric_occurrence_is_calc_result'
                else:typ='one_prior_calc_result_but_multiple_numeric_occurrences'
                C['slot_'+typ]+=n
                status[a]=typ;selected[a]=ids
                if ids:
                    has_calc=True
                    for ej in ids:uses[ej].append((j,n))
                if typ=='unique_prior_numeric_occurrence_is_calc_result':
                    has_strict=True;strict_uses[next(iter(ids))].append((j,n))
            if has_calc:C['invocation_any_calc_candidate']+=1;exprdocs.add('any_calc_candidate')
            if has_strict:C['invocation_any_unique_calc_occurrence']+=1;exprdocs.add('any_unique_calc_occurrence')
            repeated=[(a,n) for a,n in Counter(w).items() if n>=2]
            if repeated:C['invocation_repeated_operand_value']+=1;exprdocs.add('repeated_operand_value')
            rs=set()
            for a,n in repeated:
                typ=status[a];groups[typ]+=1;C['repeat_slots_'+typ]+=n;rs.add(typ)
            for typ in rs:C['repeat_invocation_'+typ]+=1;exprdocs.add('repeat_'+typ)
            # Data-driven repeated contiguous raw subexpression candidates,
            # >=2 operands, two nonoverlap spans, identical raw bytes.
            # This is ONLY possible common-subexpression syntax, not alias.
            raw=d[p:e-len(F.bound)];L=list(LEX.finditer(raw))
            assert tuple(m.group() for m in L)==w
            S=defaultdict(list)
            for a in range(len(L)):
                for b2 in range(a+1,len(L)):
                    S[raw[L[a].start():L[b2].end()]].append((a,b2))
            lengths=set()
            for z,Q in S.items():
                if any(b2<c or d2<a for ia,(a,b2) in enumerate(Q) for c,d2 in Q[ia+1:]):
                    lengths.add(len(LEX.findall(z)));subgroups[len(LEX.findall(z))]+=1
            if lengths:C['invocation_repeated_raw_subexpression_candidate']+=1;exprdocs.add('repeated_raw_subexpression_candidate')
        C['unique_completed_calc_sources']=len(all_ev)+C.get('unique_completed_calc_sources',0)
        for ej,rows in uses.items():
            refcounts['calc_sources_with_candidate_use']+=1
            if len({j for j,n in rows})>=2:refcounts['calc_sources_candidate_in_multiple_later_invocations']+=1;exprdocs.add('candidate_cross_invocation')
            if sum(n for j,n in rows)>=2:refcounts['calc_sources_candidate_in_multiple_later_slots']+=1
        for ej,rows in strict_uses.items():
            refcounts['calc_sources_with_unique_occurrence_use']+=1
            if len({j for j,n in rows})>=2:refcounts['calc_sources_unique_occurrence_multiple_later_invocations']+=1
            if sum(n for j,n in rows)>=2:refcounts['calc_sources_unique_occurrence_multiple_later_slots']+=1
        docs.update(exprdocs)
    assert C['invocations']==sum(arity.values())
    assert sum(C['slot_'+z] for z in ('no_prior_calc','multiple_prior_calc_results',
        'unique_prior_numeric_occurrence_is_calc_result','one_prior_calc_result_but_multiple_numeric_occurrences'))==C['operand_slots']
    return dict(cp=F.wire_sha256,root_source=dict(bound=F.bound.hex(),left=F.left.hex(),marker=F.marker),
        docs_fit=len(D),fit_digest_len8le=h.hexdigest(),arity=dict(arity),counts=dict(C),
        repeated_value_groups=dict(groups),doc_counts=dict(docs),completed_source_use_counts=dict(refcounts),
        repeated_raw_subexpression_group_arities=dict(subgroups),wall_s=time.perf_counter()-start,
        scope='Root invocation nested FIT only. Exact raw spelling and causal completed calculator field provenance candidates, no known arithmetic, no answer validation. Unique earlier raw occurrence identifies source only conditionally on the history-pointer arm (could be fresh literal in broader raw model). Ambiguous equals do not prove alias. All matched calculator result values are already observed raw bytes when later invoked; not evidence of unobserved shared stochastic intermediate. Repeated raw substrings are candidate common subexpressions only.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
