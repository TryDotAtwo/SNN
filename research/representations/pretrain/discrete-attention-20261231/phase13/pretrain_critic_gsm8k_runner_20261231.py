"""Prospective external evaluation driver. Requires a frozen decoder adapter.
Do not run on official TEST before root confirms all CPs/renderers/policies frozen.
"""
import math,time,collections,json
from fractions import Fraction
from pretrain_critic_gsm8k_eval_20261231 import *
# Decoder adapter contract:
#   factory()->fresh state
#   model.logprob(byte)->natural logarithm of proper law (or prob(byte))
#   model.observe(byte)->advance state (one raw byte)
#   model.argmax() or greedy()->0..255 under same proper law, frozen tie rule.
#   Prefix rendering is explicitly provided and does not add any future suffix.
# No model receives evaluator marker offsets, operator trees, output value, cap
# specific to target, shortlist or external calculator.
def prime(factory,prefix):
    z=factory()
    for b in prefix:z.observe(b)
    return z
def greedy(factory,prefix,cap,kind,audit=False):
    z=prime(factory,prefix);out=bytearray()
    info=z.audit_start() if audit and hasattr(z,'audit_start') else {}
    for _ in range(cap):
        b=z.argmax() if hasattr(z,'argmax') else z.greedy()
        if not isinstance(b,int) or not 0<=b<256:raise ValueError('bad greedy symbol')
        out.append(b);z.observe(b)
        if kind=='annotation' and out.endswith(b'>>'):break
        if kind=='answer' and out.endswith(b'\n'):
            # Stop only on own emitted complete final line, no injection.
            if complete_final_value(bytes(out)) is not None:break
    return (bytes(out),info) if audit else bytes(out)
def score_doc(factory,raw):
    z=factory();L=[0.]
    for b in raw:
        if hasattr(z,'logprob'):
            lp=z.logprob(b)
            if not math.isfinite(lp) or lp>1e-12:raise ValueError('invalid log probability')
            L.append(L[-1]-lp/math.log(2))
        else:
            p=z.prob(b)
            if not 0<p<=1:raise ValueError('driver requires positive probability reserve')
            L.append(L[-1]-math.log2(p))
        z.observe(b)
    return L
# The cumulative differences below assume positive probabilities (true of
# the artifact's ordinary reserve). Use direct interval logs if zeros possible.
def condition_score(L,prefix,target):
    a=len(prefix);b=a+len(target)
    return L[b]-L[a]
def evaluate(factory,fit,test,renderer=lambda q,a:q+b'\n'+a,free_answer=True,free_annotations=True):
    """Aggregate-only; no raw text, outputs or hidden cases returned by default.
    Score all documents, conditional arithmetic outcomes for verified spans,
    and full question-only free answers separately. Timing includes prime.
    """
    time0=time.perf_counter();T=train_index(fit,renderer);index_seconds=time.perf_counter()-time0
    A=collections.defaultdict(lambda:collections.Counter());D=collections.Counter();F=collections.Counter()
    for ex in test:
        q=ex['question'].encode();a=ex['answer'].encode()
        raw=renderer(q,a);qprefix=renderer(q,b'')
        # Explicit prefix consistency; needed to avoid external boundary leakage.
        assert raw.startswith(qprefix)
        L=score_doc(factory,raw)
        D['docs']+=1;D['bytes']+=len(raw);D['bits']+=L[-1]
        D['question_bits']+=L[len(qprefix)]
        D['answer_bits']+=L[-1]-L[len(qprefix)]
        D['answer_bytes']+=len(raw)-len(qprefix)
        if free_answer:
            out=greedy(factory,qprefix,T['answer_byte_cap'],'answer')
            expected=official_answer(a);got=official_answer(out)
            F['questions']+=1;F['generated_bytes']+=len(out)
            F['official_valid']+=got is not None
            F['official_exact']+=expected is not None and got==expected
            v=complete_final_value(out)
            v0=complete_final_value(a,True)
            F['strict_valid']+=v is not None
            F['strict_reference_valid']+=v0 is not None
            F['strict_exact']+=v is not None and v0 is not None and v==v0
            F['cap_hit']+=len(out)==T['answer_byte_cap']
        D['raw_annotation_opens']+=a.count(b'<<')
        D['raw_annotation_closes']+=a.count(b'>>')
        for r in annotations(ex,renderer):
            status=r['status'];D['annotation_'+status]+=1
            if 'target' not in r:continue
            prefix,target=r['prefix'],r['target']
            assert raw.startswith(prefix+target)
            bits=condition_score(L,prefix,target)
            D['all_paired_annotation_bits']+=bits
            D['all_paired_annotation_bytes']+=len(target)
            if status!='verified':continue
            S=stratum(r,T);keys=['all',f"depth_{S['depth']}"]
            # Frozen independent strata, not exclusive; include intersections
            # separating genuine compositional transfer from lexical copying.
            for k,v in S.items():
                if k!='depth':keys.append(f'{k}={int(v)}')
            if S['all_atoms_seen'] and S['all_local_interfaces_seen'] and S['novel_shape']:keys.append('A_familiar_local_novel_global')
            elif S['all_atoms_seen'] and not S['all_local_interfaces_seen']:keys.append('B_novel_interface')
            elif not S['all_atoms_seen']:keys.append('C_novel_atom')
            if S['novel_operand_tuple_given_shape'] and not S['rhs_raw_in_prior']:keys.append('new_operand_no_prior_raw_rhs')
            if S['novel_expression'] and not S['value_seen_in_fit_annotations'] and not S['value_lexeme_in_prior']:keys.append('new_expression_value_not_in_prior_or_fit_annotations')
            if not S['rhs_raw_in_fit'] and not S['rhs_raw_in_prior']:keys.append('strict_raw_rhs_novel')
            if free_annotations:
                out,info=greedy(factory,prefix,T['annotation_byte_cap'],'annotation',audit=True)
                v=annotation_free_value(out)
            for k in keys:
                z=A[k];z['n']+=1;z['bits']+=bits;z['bytes']+=len(target)
                if free_annotations:
                    z['raw_exact']+=out==target;z['semantic_exact']+=v is not None and v==r['value']
                    z['terminated_numeric']+=v is not None;z['generated_bytes']+=len(out)
                    z['cap_hit']+=len(out)==T['annotation_byte_cap']
                    if info:
                        z['active_at_prefix']+=bool(info.get('active'))
                        z['fresh_activation']+=bool(info.get('just_started'))
                        op=info.get('operator_id')
                        arithmetic=info.get('just_started') and op in range(6)
                        z['fresh_native_arithmetic']+=bool(arithmetic)
                        z['fresh_order_copy']+=bool(info.get('just_started') and op in (6,7))
                        z['fresh_plain_copy']+=bool(info.get('just_started') and op in (8,9))
                        z['fresh_literal_or_lookup']+=bool(info.get('just_started') and op in (254,255))
                        if arithmetic:
                            pending=info.get('pending',b'')
                            prefixhit=bool(pending) and target.startswith(pending)
                            z['native_correct_atom_prefix']+=prefixhit
                            z['native_greedy_prefix_cert_ge_half']+=prefixhit and info.get('gate',0)>=.5
    return dict(train_digest=T['digest'],test_digest=raw_digest(test),raw=dict(D),
                full_q_only=dict(F),annotation_strata={k:dict(v) for k,v in sorted(A.items())},
                index_seconds=index_seconds,includes_index_build_plus_evaluation=True,seconds=time.perf_counter()-time0,
                train_caps=dict(answer=T['answer_byte_cap'],annotation=T['annotation_byte_cap']))
