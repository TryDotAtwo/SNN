"""Frozen train-only learned raw relation head on the PREVIOUSLY INSPECTED development split.
No retuning. Same corpus/labels/overlap flags as original CLUTRR prereg; final not accessed.
Args: frozen v1 JSON; frozen relation configuration JSON. Dependencies: cached exact code in
pretrain_experiments_clutrr_20261231 and two pretrain_architecture_raw_*_20261231 modules."""
import csv,ast,hashlib,json,io,math,resource,sys,time,urllib.request
from collections import Counter
import clutrr_driver as d
import raw_synthesis as layer
def main():
    st=time.perf_counter(); rawdata=open(sys.argv[1],'rb').read(); assert hashlib.sha256(rawdata).hexdigest()=='4bf8825466d5f4585edb250e5a710bcc37728041841d105a55fd9061d729031d'
    cp0=json.loads(rawdata); cp=json.load(open(sys.argv[2]));h=d.Head(cp0);a,am=d.get('train');v,vm=d.get('validation')
    labels=sorted({y for p,y in a});trainset={p for p,y in a}
    b=urllib.request.urlopen(d.baseurl+'train.csv',timeout=55).read();assert hashlib.sha256(b).hexdigest()==d.pins['train']
    alls=set()
    for row in csv.DictReader(io.StringIO(b.decode())):
        k,l=ast.literal_eval(row['query']);alls.add((row['story']+'\n'+k+'\t'+l+'\n').encode())
    def base(doc):return [h.bg(doc[max(0,j-2):j],x) for j,x in enumerate(doc)]
    stats=[];budget={'true_plus_reference_s':0.,'closedset_all_candidates_s':0.}
    for p,y in v:
        t=time.perf_counter();b=base(p+y);lp,covered,hits=layer.logprobs(cp,p+y,b,details=True);bg=[math.log(q) for q in b]
        assert len(lp)==len(bg)==len(p+y)
        alt=lp[len(p):];bal=bg[len(p):]; gain=math.fsum(x-z for x,z in zip(lp,bg))
        budget['true_plus_reference_s']+=time.perf_counter()-t;t=time.perf_counter()
        scores={};ref={}
        for cand in labels:
            if cand==y:score=alt;src=bal
            else:
                b2=base(p+cand);a2=layer.logprobs(cp,p+cand,b2)
                score=a2[len(p):];src=[math.log(q) for q in b2[len(p):]]
                # NOT just a headline: each counterfactual candidate must generate identical
                # prefix scores to the observed true document before the alternative string.
                assert a2[:len(p)]==lp[:len(p)]
            scores[cand]=math.fsum(score);ref[cand]=math.fsum(src)
        t1=d.winner(scores)==y;t0=d.winner(ref)==y
        stats.append(dict(fit=p in trainset,full=p in alls,n=len(p+y),ny=len(y),nll=-math.fsum(lp),
            bg_nll=-math.fsum(bg),answer_nll=-math.fsum(alt),answer_bg_nll=-math.fsum(bal),gain=gain,
            wins=int(t1),wins0=int(t0),favorable=int(t1 and not t0),adverse=int(t0 and not t1),covered=covered,hits=hits))
        budget['closedset_all_candidates_s']+=time.perf_counter()-t
    out={}
    for k,subset in [('all',stats),('not_in_fitted_train',[r for r in stats if not r['fit']]),
                     ('absent_entire_official_train',[r for r in stats if not r['full']])]:
        def S(k):return math.fsum(r[k] for r in subset)
        out[k]=dict(docs=len(subset),bytes=int(S('n')),answer_bytes=int(S('ny')),
            bpb=S('nll')/S('n')/math.log(2),base_bpb=S('bg_nll')/S('n')/math.log(2),
            answer_bpb=S('answer_nll')/S('ny')/math.log(2),base_answer_bpb=S('answer_bg_nll')/S('ny')/math.log(2),
            gain_nats=S('gain'),declared_emit_eligible=int(S('covered')),true_hits_at_emit=int(S('hits')),
            improved_rows=sum(r['gain']>0 for r in subset),worse_rows=sum(r['gain']<0 for r in subset),
            eligible_by_row_count=sum(r['covered']>0 for r in subset),answer_correct=int(S('wins')),base_answer_correct=int(S('wins0')),
            model_only_answer_correct=int(S('favorable')),bg_only_answer_correct=int(S('adverse')))
    print(json.dumps(dict(training_data=am,validation_data=vm,evaluated_config=cp,
        joint_predictor_json_bytes=len(d.jbytes(dict(background={'base':cp0['base'],'order':2},memory=cp))),
        metadata='Frozen train-only architecture, previously inspected public validation, official test not accessed.',
        results=out,eval_cost_seconds=budget,whole_wall_s=time.perf_counter()-st,combined_process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
if __name__=='__main__':main()
