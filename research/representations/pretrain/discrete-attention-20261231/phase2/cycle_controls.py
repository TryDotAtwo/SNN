
import random,json,time,itertools
import raw_document_mixture as mix
def corpus(count,seed):
    rng=random.Random(seed);docs=[];targets=[];pairs=[]
    for graph in range(count):
        names=[]
        while len(names)<5:
            w=bytes(rng.choices(range(65,91),k=3))
            if w not in names:names.append(w)
        facts=list(range(5));rng.shuffle(facts); qs=list(range(5));rng.shuffle(qs)
        for sign in (1,-1):
            b=bytearray();group=[]
            def append(w): b.extend(w+b' ')
            for i in facts:
                for w in (names[i],b'r',names[(i+1)%5],b'X'):append(w)
            for i in qs:
                for w in (b'r',b'r',names[i]):append(w)
                lo=len(b);append(names[(i+sign*2)%5]);group.append((lo,lo+3));append(b'X')
            docs.append(bytes(b));targets.append(group)
    return docs,targets
train,_=corpus(3,731901);held,regions=corpus(4,274919)
now=time.monotonic()
opt=dict(order=1,slots=3,native_tags=0,max_reads=2,max_fronts=2,denominator=4,max_components=2,mixture_denominator=8,probe_docs=6,em_rounds=1)
def fit_eval(opt):
    t=time.monotonic();m=mix.train(train,**opt);l=[]
    for d,pos in zip(held,regions):
        z=mix.logprobs(m,d);all=-sum(z);one=-sum(z[i] for l,h in pos[:1] for i in range(l,h));follow=-sum(z[i] for l,h in pos[1:] for i in range(l,h))
        l.append((all,one,follow))
    print(json.dumps({'options':opt,'wall':time.monotonic()-t,'held_bytes':sum(map(len,held)),'result':m['diagnostics'],'held_nll':list(map(sum,zip(*l))),'components':m['components'],'serialized_bytes':len(json.dumps(m,separators=(',',':')).encode())}),flush=True)
    return m

from raw_register_v1 import _base_stream
import raw_synthesis as syn
def measures(cp):
    ok=[];local=[];nll=0.;ansn=0.
    for di,(doc,reg) in enumerate(zip(held,regions)):
        bg=list(_base_stream(cp['base'],cp['order'],doc))
        atoms=[syn.logprobs(c['program'],doc,bg) for c in cp['components']]
        local.append(-sum(math.log(sum(c['tickets']/cp['mixture_denominator']*math.exp(v[t]) for c,v in zip(cp['components'],atoms))) for t in range(len(doc))))
        opts=sorted(set(doc.split()[k] for k in range(0,5*4,4)))
        assert len(opts)==5
        success=[]
        for a,b in reg:
            cand=[sum(mix.logprobs(cp,doc[:a]+v)[a:]) for v in opts]
            best=max(cand);ranked=[v for v,sc in zip(opts,cand) if sc==best]
            success.append(len(ranked)==1 and ranked[0]==doc[a:b])
        lp=mix.logprobs(cp,doc);nll-=sum(lp);ansn-=sum(lp[k] for lo,hi in reg for k in range(lo,hi))
        ok.append(success)
    return dict(unique_first=sum(a[0] for a in ok),unique_later=sum(sum(a[1:]) for a in ok),
       both_pair_later=sum(ok[i][j] and ok[i+1][j] for i in range(0,len(ok),2) for j in range(1,5)),
       correct_by_direction=[sum(sum(a[1:]) for a in ok[k::2]) for k in (0,1)],nll_nats=nll,answer_nats=ansn,reset_mixture_each_byte_nll=sum(local))
import math
models=[]; out=[]
for params in (opt, dict(opt,max_components=1),dict(opt,max_reads=1)):
   c=mix.train(train,**params);models.append(c);out.append(measures(c))
bg=dict(models[0]);bg['components']=[{'tickets':8,'program':{'off':True,'weight':0,'denominator':4}}];out.append(measures(bg))
print(json.dumps({'metrics':out,'cp':models[0]}))
