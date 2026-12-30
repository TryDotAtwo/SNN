"""Standalone pre-registered CLUTRR screen. Place pretrain_raw_register_v1.py alongside.
Only public train/validation accessed, never the official test.
python driver.py [output_checkpoint.json]; all benchmark data stays out of artifact."""
import ast,csv,hashlib,io,json,math,re,resource,sys,time,urllib.request,warnings
from collections import Counter,defaultdict
import numpy as np
import pretrain_raw_register_v1 as m
baseurl='https://raw.githubusercontent.com/kliang5/CLUTRR_huggingface_dataset/66579a30eeefa8d254d6cc8d10044be4a249528e/gen_train23_test2to10/'
pins={'train':'433834e398432566ada893abf3345c1d330a9ad354372d8abced31deeec2c8a8',
      'validation':'60c38705e4ea1da94b31cb185bf2fc9193fcb2f88c5de86461bb0d907194a729'}
LABELS='aunt son-in-law grandfather brother sister father mother grandmother uncle daughter-in-law grandson granddaughter father-in-law mother-in-law nephew son daughter niece husband wife sister-in-law'.split()
now=time.perf_counter
def get(split):
    if split not in pins: raise ValueError('unregistered split')
    data=urllib.request.urlopen(baseurl+split+'.csv',timeout=45).read()
    assert hashlib.sha256(data).hexdigest()==pins[split]
    rows=list(csv.DictReader(io.StringIO(data.decode('utf8'))))
    rows.sort(key=lambda r:hashlib.sha256(r['id'].encode()).digest())
    out=[];used=0; sh=hashlib.sha256()
    for r in rows:
        u,v=ast.literal_eval(r['query'])
        prompt=(r['story']+'\n'+u+'\t'+v+'\n').encode('utf8'); target=((r.get('target_text') or LABELS[int(r['target'])])+'\n').encode('utf8');doc=prompt+target
        if used+len(doc)>65536:break
        used+=len(doc);sh.update(len(doc).to_bytes(8,'big'));sh.update(doc)
        out.append((prompt,target))
    return out,dict(population=len(rows),docs=len(out),bytes=used,digest=sh.hexdigest())
def jbytes(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode('ascii')
def normt(s):return re.findall(r'\w+',s.decode('utf8').lower())
def train_nb(rows):
    counts=defaultdict(Counter); labels=Counter(); voc=set()
    for prompt,target in rows:
        a=target.decode(); ts=normt(prompt);labels[a]+=1;counts[a].update(ts);voc.update(ts)
    return dict(labels=dict(labels),counts={a:dict(c) for a,c in counts.items()},V=len(voc))
def pred_nb(model,prompt):
    ts=Counter(normt(prompt));V=model['V']+1
    vals={}
    for a,c in model['counts'].items():
        tot=sum(c.values())+V
        vals[a.encode()]=math.log(model['labels'][a]/sum(model['labels'].values()))+sum(n*math.log((c.get(s,0)+1)/tot) for s,n in ts.items())
    return winner(vals)
def winner(d):return min(d,key=lambda k:(-d[k],k))
class Head:
    def __init__(self,cp):
        self.cp=cp;self.d=cp['order'];self.tab={bytes.fromhex(h):{int(x):n for x,n in r.items()} for h,r in cp['base'].items()}
        self.ct={h:(sum(r.values()),len(r)) for h,r in self.tab.items()}
        self.mem=cp['denominator']
    def bg(self,tail,x):
        den,_=self.ct[b''];p=(self.tab[b''].get(x,0)+.5)/(den+128)
        for l in range(1,min(len(tail),self.d)+1):
            h=tail[-l:];r=self.tab.get(h)
            if r:
                n,k=self.ct[h];p=(r.get(x,0)+k*p)/(n+k)
        return p
    def ppm(self,tail,x):
        ex=set();esc=1.
        for l in range(min(len(tail),self.d),-1,-1):
            h=tail[-l:] if l else b'';r=self.tab.get(h,{})
            avail={a:c for a,c in r.items() if a not in ex}
            if not avail:continue
            n=sum(avail.values());u=len(avail);d=n+(u if len(ex)+u<256 else 0)
            if x in avail:return esc*avail[x]/d
            esc*=u/d;ex.update(avail)
        return esc/(256-len(ex))
    def run(self,state,doc):
        alpha,tail=state;alpha=alpha.copy(); score=[[],[],[]]
        for x in doc:
            b=self.bg(tail,x); q=self.ppm(tail,x)
            prev=tail[-1] if len(tail)>=1 else 256;pp=tail[-2] if len(tail)>=2 else 256
            ei=m._leaf(self.cp['emit'],(prev,pp));wi=m._leaf(self.cp['write'],(x,prev));e=self.cp['emit'][ei]['k']/self.mem;w=self.cp['write'][wi]['k']/self.mem
            g=np.full(257,(1-e)*b); g[x]+=e; g[256]=b;p=float(alpha@g);assert p>0
            for arr,prob in zip(score,[p,b,q]):arr.append(math.log(prob))
            alpha*=g*((1-w)/p);alpha[x]+=w;tail=(tail+bytes((x,)))[-max(2,self.d):]
        return (alpha,tail),score
    def initial(self):
        a=np.zeros(257);a[-1]=1.;return (a,b'')
def aggregate(results):
    full=sum(r['n'] for r in results);ans=sum(r['na'] for r in results);n=len(results)
    arr=lambda key,k:sum(r[key][k] for r in results)
    return dict(docs=n,bytes=full,answer_bytes_incl_LF=ans,
        full_bpb=[-arr('full',k)/full/math.log(2) for k in range(3)],
        answer_bpb=[-arr('answer',k)/ans/math.log(2) for k in range(3)],
        closed_set_correct=[arr('correct',k) for k in range(5)],
        local_vs_register_paired={'register_only':sum(r['correct'][0] and not r['correct'][1] for r in results),
                                  'local_only':sum(r['correct'][1] and not r['correct'][0] for r in results)},
        full_nll_better_vs_bg=sum(r['full'][0]>r['full'][1] for r in results),
        full_ll_gain_vs_bg_nats=sum(r['full'][0]-r['full'][1] for r in results))
def main(outfile=None):
    start=now();a,tr_meta=get('train');data_train_wall=now()-start
    # Freeze immutable trainer parameters; heldout never consulted.
    t=now();cpu=time.process_time();cp=m.train([p+y for p,y in a],order=2,denominator=4,max_leaves=4,max_rounds=7)
    fit=now()-t;fit_cpu=time.process_time()-cpu
    data=jbytes(cp);cp_digest=hashlib.sha256(data).hexdigest()
    if outfile:
        with open(outfile,'wb') as f:f.write(data)
    t=now();cp=json.loads(data);H=Head(cp);restore=now()-t
    labels=sorted({y for p,y in a}); prior=Counter(y for p,y in a);major=winner(prior)
    t=now();nb=train_nb(a);nbfit=now()-t
    t=now();v,val_meta=get('validation');val_load=now()-t
    overlap=len({p for p,y in a}&{p for p,y in v})
    # Structural sanity independent of validation outcomes: mass of PPM-C over all 256 symbols.
    for tail in set([b'']+[p[-2:] for p,y in a]+[p[:2] for p,y in a]):
        assert abs(sum(H.ppm(tail,x) for x in range(256))-1.)<1e-10
    evalstart=now();results=[];true_eval_t=0;checkt=0;ask_t=0;worst=0
    for p,y in v:
        t=now();st,logs=H.run(H.initial(),p);_,ans=H.run(st,y);true_eval_t+=now()-t
        t=now(); raw=m.logprobs(cp,p+y); bs=m.base_logprobs(cp,p+y)
        discrepancy=max(float(np.max(np.abs(np.array(raw)-np.array(logs[0]+ans[0])))),float(np.max(np.abs(np.array(bs)-np.array(logs[1]+ans[1])))))
        worst=max(worst,discrepancy);assert discrepancy<1e-8
        checkt+=now()-t; t=now()
        scores=[{} for _ in range(3)]
        for act in labels:
            if act==y:lps=ans
            else:_,lps=H.run(st,act)
            for z,ar in zip(scores,lps):z[act]=math.fsum(ar)
        preds=[winner(z) for z in scores]+[major,pred_nb(nb,p)]
        results.append(dict(n=len(p+y),na=len(y),full=[math.fsum(l+r) for l,r in zip(logs,ans)],answer=[math.fsum(z) for z in ans],correct=[int(z==y) for z in preds]))
        ask_t+=now()-t
    total=aggregate(results)
    print(json.dumps(dict(dataset='CLUTRR gen_train23_test2to10; official test not accessed',train=tr_meta,validation=val_meta,
        identical_train_val_prompt_count=overlap,unseen_validation_label_docs=sum(y not in labels for p,y in v),
        heads_order=['latent-register','same-table Witten-Bell','same-table PPM-C'],answer_extra=['train majority','supervised word naive Bayes'],
        metrics=total,frozen_model=dict(sha256=cp_digest,json_bytes=len(data),predictive_json_bytes=len(jbytes({k:v for k,v in cp.items() if k!='train'})),base_only_json_bytes=len(jbytes({'order':2,'base':cp['base']})),
        nb_json_bytes=len(jbytes(nb)),train_trace=cp['train'],emit_leaves=sum('k' in row for row in cp['emit']),write_leaves=sum('k' in row for row in cp['write']),
        train_labels=len(labels),train_majority_count=prior[major]),
        cost_seconds=dict(train_fetch_decode=data_train_wall,train_register_fit_wall=fit,train_register_fit_cpu=fit_cpu,restore_plus_indexes=restore,naivebayes_train=nbfit,
        val_fetch_decode=val_load,three_heads_true_path_seconds=true_eval_t,all_answer_controls_seconds=ask_t,
        reference_per_position_audit_seconds=checkt,whole_evaluation=now()-evalstart,whole_script=now()-start),
        max_abs_reference_difference=worst,peak_child_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        allow_nan=False,indent=2))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else None)
