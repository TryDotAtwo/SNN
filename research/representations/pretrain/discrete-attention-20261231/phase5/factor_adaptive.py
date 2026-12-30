"""Independent TRAIN-only hurdle on precommitted one/two-read frozen general adaptive relational policy.
No dev/final. Compare actual conditional score on every candidate, not paid corpus-wide read counts."""
import json,math,time,sys
import factorfit as z
import adaptive_probe as r
def main(heads,base):
    grp=z.groups('train',2,65536);B=z.WB(base['rows']);out={};start=time.perf_counter()
    for x in [1,2]:
        rec=heads[1]['runs'][1]['completed'][x];assert rec['limit']==x
        wire=bytes.fromhex(rec['wire_hex']);rows=[];all4=acc=ng=changes=chpaths=0
        for q in grp:
            w=0
            for e in q:
                votes=[];gold=-1;flag=False
                for a in e.aa:
                    doc=e.p+a;b=B.ps(doc);lp=r.raw_logprobs(wire,doc,b);t=len(e.p);ans=math.fsum(lp[t:]);votes.append(ans); changed=any(v!=math.log(z) for v,z in zip(lp[t:],b[t:]));flag|=changed;chpaths+=changed
                    if a==e.y:gold=ans;full=math.fsum(lp)
                j=e.aa.index(e.y);v=votes[j]-votes[1-j];p=max(0.,-v)+math.log1p(math.exp(-abs(v)))
                pred=e.aa[0] if votes[0]>votes[1] else e.aa[1] if votes[1]>votes[0] else min(e.aa)
                w+=int(pred==e.y);changes+=flag;rows.append([gold,full,v,p,len(e.y),len(e.raw)])
            all4+=int(w==len(q));acc+=w
        n=len(rows);out[x]=dict(docs=n,correct=acc,all_four=all4,any_changed_candidate_paths=chpaths,prompts_with_any_changed_candidate_path=changes,full_bpb=-math.fsum(v[1] for v in rows)/sum(v[5] for v in rows)/math.log(2),answer_bpb=-math.fsum(v[0] for v in rows)/sum(v[4] for v in rows)/math.log(2),mean_signed_logit=math.fsum(v[2] for v in rows)/n,choice_bits=math.fsum(v[3] for v in rows)/n/math.log(2))
    print(json.dumps(dict(raw_train_sha=z.digest(grp),frozen=out,wall_s=time.perf_counter()-start,dev_opened=False,final_opened=False),indent=2))
if __name__=='__main__':main(*[json.load(open(v)) for v in sys.argv[1:]])