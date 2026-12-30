
import math,random,time,json
import raw_gated_synthesis as gated, raw_synthesis as original, raw_document_mixture as mix
def corpus(graphs,seed):
    rng=random.Random(seed);docs=[];regions=[];options=[];pred_dir=[]
    for _ in range(graphs):
        names=[]
        while len(names)<6:
            x=bytes(rng.choices(range(65,91),k=3))
            if x not in names:names.append(x)
        perm={};inv={}
        for sym in (b'r',b's'):
            p=list(range(len(names)));rng.shuffle(p);perm[sym]=p
            y=[p.index(j) for j in range(len(p))];inv[sym]=y
        st=[(s,i,perm[s][i]) for s in (b'r',b's') for i in range(len(names))];rng.shuffle(st)
        qs=[(b'r',b's',rng.randrange(6)),(b's',b'r',rng.randrange(6)),(b'r',b'r',rng.randrange(6)),(b's',b's',rng.randrange(6))]
        rng.shuffle(qs)
        for sign,F in ((1,perm),(-1,inv)):
            b=bytearray();pos=[];ans=[]
            def add(x):b.extend(x+b' ')
            for s,i,j in st:
                for x in [names[i],s,names[j],b'X']:add(x)
            for f,g,i in qs:
                for x in [g,f,names[i]]:add(x)
                j=F[g][F[f][i]];start=len(b);add(names[j]);pos.append((start,start+len(names[j])))
                ans.append(names[j]);add(b'X')
            docs.append(bytes(b));regions.append(pos);options.append(names[:]);pred_dir.append(ans)
    return docs,regions,options,pred_dir
T,_,_,_=corpus(2,419553);V,R,O,A=corpus(3,881249)
kw=dict(order=1,slots=3,native_tags=0,max_reads=2,max_fronts=1,denominator=4,max_components=2,mixture_denominator=8,probe_docs=len(T),em_rounds=1)
def run(which):
    mix.synth=which
    start=time.monotonic();ck=mix.train(T,**kw);dt=time.monotonic()-start
    success=[];wn=0;an=0.;total=0;tg=0;independent=0;ans_n=0.;mode=[]
    for doc,reg,options,ans in zip(V,R,O,A):
        p=mix.logprobs(ck,doc);total-=sum(p);an-=sum(p[k] for lo,hi in reg[1:] for k in range(lo,hi))
        pred=[]
        for lo,hi in reg:
            rr=[sum(mix.logprobs(ck,doc[:lo]+v)[lo:]) for v in options];win=max(rr);v=[x for x,p in zip(options,rr) if p==win]
            pred.append(v[0] if len(v)==1 else None)
        success.append(pred)
    both=0;ndif=0;one=[0,0]
    for i in range(0,len(V),2):
        for k in range(1,len(R[i])):
            diff=A[i][k]!=A[i+1][k]
            if diff:
                ndif+=1;one[0]+=int(success[i][k]==A[i][k]);one[1]+=int(success[i+1][k]==A[i+1][k])
                both+=int(success[i][k]==A[i][k] and success[i+1][k]==A[i+1][k])
    print(json.dumps(dict(source=which.__name__,fit_secs=dt,train_bytes=sum(map(len,T)),held_bytes=sum(map(len,V)),held_nll=total,held_answer_later=an,
          all_later_unique=sum(p==a for pp,aa in zip(success,A) for p,a in zip(pp[1:],aa[1:])),
          directionally_different_pairs=ndif,both_correct=both,correct_on_different_by_direction=one,
          eligible_after_first=sum(len(x)-1 for x in A),diag=ck['diagnostics'],components=ck['components'])),flush=True)
    return ck

run(original)
run(gated)
