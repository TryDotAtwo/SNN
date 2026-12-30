"""Post-hoc validity audit (no refit/tuning). Requires pretrain_raw_register_v1.py and the
original driver named clutrr_driver.py. Train IDs/text only used to flag exact repeats."""
import ast,csv,hashlib,io,json,sys,time,urllib.request
from collections import Counter
import clutrr_driver as d

def all_keys(split):
    data=urllib.request.urlopen(d.baseurl+split+'.csv',timeout=55).read()
    assert hashlib.sha256(data).hexdigest()==d.pins[split]
    out=[]
    for r in csv.DictReader(io.StringIO(data.decode())):
        u,v=ast.literal_eval(r['query'])
        p=(r['story']+'\n'+u+'\t'+v+'\n').encode()
        y=((r.get('target_text') or d.LABELS[int(r['target'])])+'\n').encode()
        out.append((p,y,r['id']))
    return out
def main():
    st=time.perf_counter();model=json.load(open(sys.argv[1]));assert hashlib.sha256(d.jbytes(model)).hexdigest()=='4bf8825466d5f4585edb250e5a710bcc37728041841d105a55fd9061d729031d'
    a,_=d.get('train');v,_=d.get('validation');full_a=all_keys('train');full_v=all_keys('validation')
    aset={p for p,y in a};full_aset={p for p,y,i in full_a};full_ids={i for p,y,i in full_a}
    h=d.Head(model);nb=d.train_nb(a);prior=Counter(y for p,y in a);labels=sorted(prior)
    stats={}
    import math
    for group in ('all','exact_repeat_in_fitted_train','not_in_fitted_train','absent_full_official_train'):
        result=[]
        for p,y in v:
            if not {'all':True,'exact_repeat_in_fitted_train':p in aset,'not_in_fitted_train':p not in aset,'absent_full_official_train':p not in full_aset}[group]: continue
            state,plp=h.run(h.initial(),p);_,ylp=h.run(state,y);scores=[{} for _ in range(3)]
            for a1 in labels:
                if a1==y: lps=ylp
                else:_,lps=h.run(state,a1)
                for z,ar in zip(scores,lps):z[a1]=math.fsum(ar)
            pred=[d.winner(s) for s in scores]+[d.winner(prior),d.pred_nb(nb,p)];result.append(dict(n=len(p+y),na=len(y),full=[math.fsum(l+r) for l,r in zip(plp,ylp)],answer=[math.fsum(s) for s in ylp],correct=[int(e==y) for e in pred]))
        stats[group]=d.aggregate(result) if result else None
    print(json.dumps(dict(classification='POST-HOC overlap audit only; no refit, no changed policy or official test',
        full_official_validation_ids_also_in_official_train=sum(i in full_ids for p,y,i in full_v),
        full_official_validation_prompts_also_in_official_train=sum(p in full_aset for p,y,i in full_v),
        resource_sample_official_validation_in_full_official_train=sum(p in full_aset for p,y in v),
        fitted_train_rows=len(a),fitted_train_distinct_prompts=len(aset),audit=stats,second_pass_seconds=time.perf_counter()-st),indent=2))
if __name__=='__main__':main()
