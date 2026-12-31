"""External-only prospective SVAMP challenge evaluator. Do not fetch/open
official data until fresh Q-only predictor/controls and policy frozen.
No labels/equation/type/id are model input.
"""
import json,math,hashlib,re,unicodedata,collections,time
from decimal import Decimal
from fractions import Fraction as F
from pretrain_critic_gsm8k_eval_20261231 import Expr,value,syntax,number,official_answer,NUM_RAW
REV='78e727689e1c1bebfc4be39c446898e8e10b0518'
def qbytes(row):
    return (row['Body']+' '+row['Question']).encode('utf-8')
def canonical_text(x):
    return ' '.join(unicodedata.normalize('NFKC',x).casefold().split())
def number_shape(x):
    return re.sub(r'[0-9]+(?:\.[0-9]+)?','<num>',canonical_text(x))
def bag_shape(x):
    return tuple(sorted(re.findall(r'\w+|[^\w\s]',number_shape(x))))
def exact_scalar(x):
    # Published answer/adapter output, no expression execution in model.
    if isinstance(x,bool) or x is None:return None
    if isinstance(x,(F,int,Decimal)):
        try:return F(x)
        except (ValueError,OverflowError,ZeroDivisionError):return None
    if isinstance(x,float):
        # Adapter should return exact rational if native. For float-only
        # baseline explicitly use decimal spelling, not binary approximation.
        if not math.isfinite(x):return None
        x=str(x)
    if isinstance(x,str):x=x.encode('utf-8')
    if isinstance(x,bytes):
        try:return number(x)
        except (ValueError,ZeroDivisionError,OverflowError):return None
    return None
def lexical_values(x):
    out=set()
    for m in NUM_RAW.finditer(x):
        z=exact_scalar(m.group())
        if z is not None:out.add(z)
    return out
def training_index(gsm_rows):
    train_raw={x['question'].encode('utf-8') for x in gsm_rows}
    trcan={canonical_text(x['question']) for x in gsm_rows}
    trshape={number_shape(x['question']) for x in gsm_rows}
    trbag={bag_shape(x['question']) for x in gsm_rows}
    values=set();bad=0
    for x in gsm_rows:
        a=official_answer(x['answer'].encode('utf-8'));v=exact_scalar(a)
        if v is None:bad+=1
        else:values.add(v)
    return dict(raw=train_raw,canonical=trcan,shape=trshape,bag=trbag,answer_values=values,malformed_train_final=bad)
def eval_strata(row,T):
    q=qbytes(row);text=q.decode('utf-8');label=exact_scalar(row['Answer'])
    keys=['all',f"exact_raw_train_overlap={int(q in T['raw'])}",
          f"canonical_train_overlap={int(canonical_text(text) in T['canonical'])}",
          f"number_shape_train_overlap={int(number_shape(text) in T['shape'])}",
          f"bag_shape_train_overlap={int(bag_shape(text) in T['bag'])}"]
    if label is None:keys.append('published_label_outside_numeric_codec')
    else:
        copy=label in lexical_values(q);seen=label in T['answer_values']
        keys += [f'answer_lexical_copy_possible={int(copy)}',f'answer_value_seen_in_gsm_train={int(seen)}']
        if not copy and not seen:keys.append('novel_value_no_lexical_copy')
    # Official equation/type is strictly evaluator-only; no model sees them.
    st='equation_missing_or_outside_exact_grammar'
    if 'Equation' in row:
        try:
            e=Expr(str(row['Equation']).encode('utf-8')).parse();v=value(e)
            st='equation_agrees_published_label' if v==label else 'equation_label_disagreement'
            keys.append(f"equation_depth={syntax(e)['depth']}")
        except (ValueError,ZeroDivisionError,OverflowError,RecursionError):pass
    keys.append(st)
    if 'Type' in row:keys.append('source_type='+str(row['Type']))
    return label,keys
def read_svamp(raw_json_bytes):
    # Exact JSON decimal values, original file. No alternate split.
    rows=json.loads(raw_json_bytes,parse_float=Decimal)
    if not isinstance(rows,list) or len(rows)!=1000:raise ValueError('not original 1000 challenge')
    for r in rows:
        if not isinstance(r.get('Body'),str) or not isinstance(r.get('Question'),str) or 'Answer' not in r:
            raise ValueError('source schema mismatch')
    return rows
def score(p,label):
    if p is None or label is None:return (False,False,False)
    d=abs(p-label);return (d==0,d<F(1,10000),d<=F(1,10))
def run(rows,train_rows,predictors,body_diagnostic=True):
    # predictors maps frozen arm name -> function(raw question bytes).
    # Each must use same saved state, reset as appropriate, no target.
    T=training_index(train_rows);t=time.perf_counter()
    ext=[eval_strata(r,T) for r in rows]
    bodygroups=collections.defaultdict(list)
    for i,r in enumerate(rows):bodygroups[r['Body'].encode('utf-8')].append(i)
    ambiguous=[ids for ids in bodygroups.values() if len(ids)>=2 and len({ext[i][0] for i in ids if ext[i][0] is not None})>=2]
    exactbody_bound=sum(max(collections.Counter(ext[i][0] for i in ids if ext[i][0] is not None).values()) for ids in ambiguous)
    results={};outcomes={}
    for name,predict in predictors.items():
        start=time.perf_counter();A=collections.defaultdict(collections.Counter);N=[]
        full=[];body=[]
        for i,row in enumerate(rows):
            q=qbytes(row);label,keys=ext[i]
            v=exact_scalar(predict(q)) # only raw prompt
            ex,tiny,loose=score(v,label);full.append(ex)
            if body_diagnostic:
                u=exact_scalar(predict(row['Body'].encode('utf-8')))
                be,_,_=score(u,label);body.append(be)
            for k in keys:
                z=A[k];z['n']+=1;z['valid']+=v is not None;z['reference_valid']+=label is not None
                z['exact_correct']+=ex;z['abs_lt_1e-4_correct']+=tiny;z['abs_le_0.1_correct']+=loose
                if body_diagnostic:
                    z['body_only_correct']+=be;z['full_vs_body_only_win']+=ex and not be;z['body_vs_full_win']+=be and not ex
        outcomes[name]=full
        groups={'distinct_output_exact_body_groups':len(ambiguous),
                'rows':sum(map(len,ambiguous)),'max_body_only_correct_on_groups':exactbody_bound,
                'full_exact_correct_on_groups':sum(full[i] for ids in ambiguous for i in ids),
                'full_all_correct_groups':sum(all(full[i] for i in ids) for ids in ambiguous)}
        if body_diagnostic:groups['body_only_exact_correct_on_groups']=sum(body[i] for ids in ambiguous for i in ids)
        results[name]={'strata':{k:dict(v) for k,v in sorted(A.items())},'exact_body_contrast':groups,'seconds':time.perf_counter()-start}
    paired={}
    for a,x in outcomes.items():
        for b,y in outcomes.items():
            if a<b:paired[a+' vs '+b]={'a_only_correct':sum(u and not v for u,v in zip(x,y)),
                                       'b_only_correct':sum(v and not u for u,v in zip(x,y))}
    return {'n':len(rows),'malformed_gsm_train_final':T['malformed_train_final'],'arms':results,
            'paired_outcomes':paired,'seconds':time.perf_counter()-t,
            'body_only_diagnostic':body_diagnostic}
def controls():
    assert qbytes({'Body':'x','Question':'y'})==b'x y'
    assert exact_scalar(Decimal('1.25'))==F(5,4)
    assert score(F(1),F(1))==(True,True,True)
    assert score(F(1),F(11,10))==(False,False,True)
    assert score(None,F(1))==(False,False,False)
    assert number_shape(' A 12 Cats 3.4 ')== 'a <num> cats <num>'
    return True
if __name__=='__main__':
    assert controls();print('SVAMP evaluator pure controls passed; no dataset read.')
