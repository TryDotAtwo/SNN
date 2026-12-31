"""Freeze all native heads from TRAIN; fit optional controls on TRAIN before reading EVAL. No raw literals exported."""
from pretrain_architecture_finite_actions_bench_20261231 import corpus,arrays,sh
from pretrain_architecture_finite_actions_20261231 import evaluate
from pretrain_architecture_finite_actions_codec_20261231 import Model
from pretrain_architecture_finite_actions_audit_20261231 import closure
import pretrain_architecture_finite_actions_suffix_20261231 as V
from pretrain_architecture_native_flow_codec_20261231 import pack as wb_pack
from pretrain_architecture_affix_edges_20261231 import baserows,pb
import math,json,base64,time
def check(models):
 tr={k:corpus(k,'train') for k in models};controls={};meta={};t0=time.perf_counter()
 for k,z in models.items():
    assert sh(tr[k])==z['train_sha'];F,E=arrays(z['cp']);B=baserows([tr[k][t:t+4096] for t in range(0,len(tr[k]),4096)])
    m,c=V.fit(tr[k],z['train']['wire']);controls[k]=(m,B)
    meta[k]=dict(suffix=c,wb_wire=len(wb_pack(B,set(),0,'off',{})),automaton=closure(F,E,tr[k]))
 te={k:corpus(k,'eval') for k in models};out={}
 for k,z in models.items():
    F,E=arrays(z['cp']);G,H=arrays(z['seed']);m,B=controls[k]
    for c,raw in te.items():
        a=evaluate(raw,F,E,4096);b=evaluate(raw,G,H,4096);suf=V.score(raw,m);z0=0.
        for i,x in enumerate(raw):
            if not i%4096:h=(256,256)
            z0+=math.log(pb(B,h,x));h=h[-1],x
        # Independent portable probability: integer microtickets and state transitions after scoring.
        direct=Model(base64.b64decode(z['cp']));LL=0
        for i,x in enumerate(raw):
            if not i%4096:direct.reset()
            LL+=math.log(direct.mass(x)/65536);direct.observe(x)
        Bp=lambda z:-float(z)/(len(raw)*math.log(2))
        out[k+'->'+c]=dict(fwa=Bp(a['ll']),seed=Bp(b['ll']),forget1=Bp(a['one_byte_reset_ll']),forget2=Bp(a['two_byte_reset_ll']),suffix=Bp(suf),wb2=Bp(z0),wire_replay_abs_error=abs(a['ll']-LL),gain_over_seed_nats=a['ll']-b['ll'],gain_over_matched_suffix_nats=a['ll']-suf,per_page_gain_over_seed=[u-v for u,v in zip(a['row_ll'],b['row_ll'])])
 return dict(eval_sha={k:sh(r) for k,r in te.items()},meta=meta,test=out,seconds=time.perf_counter()-t0)
