import json,time,math,base64
import raw_mixture_grammar_shared_base as sb
import raw_mixture_grammar as m
import raw_mixture_grammar_protocol as dat
from record_fold import bgp,read,rows
from record_fold_deploy import unpack
def independent_profile(d,w,ls):
    spec,g,pol=m.unpackprogram(w);o,i,a,ks,v,f=spec;rr=rows(d,o,i);mem={};seen=0
    score=sum(ls)
    for t,(r,y,c) in enumerate(rr):
        seen+=len(y)
        k=tuple(r[j] for j in ks) if len(r)==a else None
        def upd():
            if k is not None and (not pol&2 or k not in mem):mem[k]=r[v]
        if not pol&1:upd()
        use,_=read(mem,r,f,len(ks))
        if pol&1:upd()
        if t+1<len(rr) and use is not None:
            _,tar,closed=rr[t+1];active=g[int(k is not None)]/4
            if active:
                mass=math.exp(math.fsum(ls[seen:seen+len(tar)]));hit=(tar==use+bytes([o]) if closed else (use+bytes([o])).startswith(tar))
                score+=math.log((1-active)+active*hit/mass)
    return score
def lse(x):return max(x)+math.log(sum(math.exp(v-max(x)) for v in x))
def run(bg,components):
    # Corpus only TRAIN. External changing law is a semantic equivalence fixture, not a fitted model.
    docs=[e.raw for pair in [dat.group('train',i,3) for i in range(3)] for e in pair]
    record={"online_positions":0,"full_vectors":0,"online_error":0.,"registered_wb_replay_error":0.,"mass_error":0.,"greedy_checks":0,"free_mode_routes":0,"extra_base_target_scores":0,"external_base_calls_observed":0}
    for typ in ('wb','independent_dynamic'):
        for d in docs:
            sh=sb.Shared(components);old=m.Mixed(bg,components);ll=[];pred=0.
            for t,b in enumerate(d):
                h=([256,256]+list(d[:t]))[-2:]
                def bvec():
                    if typ=='wb':return [bgp(bg,h,x) for x in range(256)]
                    # A fully supported base with causal changing mode; no prospective data.
                    center=(sum(d[:t])+t)%256
                    return [(256-((x-center)%256))/32896 for x in range(256)]
                v=bvec();lp=math.log(v[b]);snap=sh.summary();out=snap.vec(v);record["mass_error"]=max(record["mass_error"],abs(math.fsum(out)-1));record["full_vectors"]+=1
                greedy=lambda:max(range(256),key=lambda x:(v[x],-x))
                def targetscore(x):
                    record["extra_base_target_scores"]+=1
                    return math.log(v[x])
                got=snap.greedy(greedy,targetscore);want=max(range(256),key=lambda x:(out[x],-x));assert got==want,(t,got,want)
                if snap.guaranteed() is not None:record["free_mode_routes"]+=1
                record["greedy_checks"]+=1
                u=sh.observe(b,lp);record["online_positions"]+=1;record["external_base_calls_observed"]+=1
                if typ=='wb':record["registered_wb_replay_error"]=max(record["registered_wb_replay_error"],abs(old.observe(b)-u))
                pred+=u;ll.append(lp)
                direct=lse([math.log(k/sum(x for x,_ in components))+independent_profile(d[:t+1],w,ll) for k,w in components])
                record['online_error']=max(record['online_error'],abs(pred-direct))
    return record
