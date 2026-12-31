"""Single independent prospective Retrosheet 2023 frozen raw-record LM evaluation.
No outcomes predicted, no source fields used as sport labels. Aggregate only.
"""
from pathlib import Path
import base64,json,hashlib,math,time,resource,collections
from pretrain_record_objects_source import get
from pretrain_record_objects_codec import unpack
from pretrain_record_objects_fit import unpack as head
from pretrain_record_objects_eval import evaluate
from pretrain_record_objects_deploy import Model
H=lambda x:hashlib.sha256(x).hexdigest()
def dd(D):
    h=hashlib.sha256()
    for d in D:h.update(len(d).to_bytes(8,'little'));h.update(d)
    return h.hexdigest()
def meta_safe(m,D):
    # No game identifiers or raw records in the aggregate.
    m=dict(m);s=m.pop('selected')
    m['panel_digest']=dd(D)
    m['member_game_counts']=[z[1] for z in s]
    m['selected_doc_bytes']=[z[3] for z in s]
    m['selected_doc_sha']=[z[4] for z in s]
    return m
t0=time.perf_counter()
b=base64.b64decode(''.join(Path(f'base{i}.b64').read_text() for i in range(3)),validate=True)
assert len(b)==84623 and H(b)=='12a7872f09d88ab9637b0a79f22729b85e2f1dbdecdc6ae3480afd6fc8128d1b'
j=json.loads(Path('pretrain_record_objects_wires.json').read_text());W=list(map(base64.b64decode,j['uncompressed_base64']))
assert list(map(H,W))==['0ec196b3cfa0c461cb4e2072653a3498a052cbc77e61fde90eaaa14f2106df0e','4d86736e7224a45fc9d6a0a18c854e96aef7ac983ec745f9e8761905c6f51789']
assert list(map(len,W))==[75,91]
B=unpack(b);src={p.name:H(p.read_bytes()) for p in sorted(Path('.').glob('*.py'))}
# Pre-frozen train panel used ONLY to derive evaluator novelty vocabulary.
Tr,tm=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878')
assert len(Tr)==30 and sum(map(len,Tr))==149052
T={y for d in Tr for ctx,pref,y,c,lp,delim in B.events(d) if c}
train_meta=meta_safe(tm,Tr);del Tr
print('FROZEN VERIFIED + original TRAIN source/vocabulary verified; now opening authorized 2023 once',flush=True)
D,meta=get(2023);assert len(D)==30 and meta['files']==30
m=meta_safe(meta,D);run_start=time.perf_counter()
r=evaluate(D,B,*W,train_values=T)
# Prespecified correctness check on first member by archive sort, independent of outcome.
# Direct byte probabilities: run learned baseline, matched control, full, same-wake remove-key.
d=D[0];rr=evaluate([d],B,*W,train_values=T)
byte=[]
for name,w,ab in [('base',b'',False),('control',W[0],False),('object',W[1],False),('object_remove_key',W[1],True)]:
    model=Model(b,w,ablate_key=ab);err=0.;z=[]
    for x in d:
        p=model.probabilities();err=max(err,abs(math.fsum(p)-1));assert min(p)>0
        z.append(model.observe(x))
    lp=math.fsum(z)
    expected=-rr['base_universal_nll'] if name=='base' else -rr['control_nll'] if name=='control' else -rr['object_nll'] if name=='object' else -rr['object_nll']-rr['same_activation_remove_key_delta_nats']
    assert abs(lp-expected)<1e-7,(name,lp,expected)
    byte.append(dict(arm=name,logp=lp,event_logp=expected,logp_difference=lp-expected,max_norm_error=err,raw_bytes=len(d)))
r.update(train_source=train_meta,test_source=m,train_complete_field_vocabulary=len(T),source_sha=src,base_sha=H(b),head_sha=list(map(H,W)),base_bytes=len(b),head_bytes=list(map(len,W)),head_rows=[len(head(x)) for x in W],full_model_bytes=[len(b)+len(x) for x in W],bytewise_first_doc=byte,eval_wall_s=time.perf_counter()-run_start,total_wall_s=time.perf_counter()-t0,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,publication_attribution_required='See https://www.retrosheet.org/gamenew.htm exact required notice.')
Path('record_result.json').write_text(json.dumps(r,sort_keys=True,indent=2))
print(json.dumps({k:r[k] for k in ('documents','raw_bytes','fields','baseline_bpb','control_bpb','object_bpb','same_slot_delta_nats','same_slot_after_incremental_wire_nats','same_activation_remove_key_delta_nats','doc_wins_losses_tied','median_doc_delta_nats','head_rows','head_bytes','test_source','bytewise_first_doc','eval_wall_s','total_wall_s','peak_rss_KiB')},sort_keys=True),flush=True)
