"""Independent frozen layout vs nominal raw model audit. Reuses only earlier factor dev n2/n4.
Checks unassisted stochastic/greedy LF-complete answer vs unconstrained closed choice.
"""
import base64,gzip,hashlib,json,math,sys,time
import factorfit as z
import raw_orbit_pointer as o
def next_greedy(M,st,check=False):
    hist,c,cur,u=st;b=M.bg.dist(cur);seen=set(M.bg.markers);L=len(u)
    # Terms away from markers and matching next letters of *any* prior word:
    # every copy role gives zero, the fresh role unconditioned ratio becomes 1/Z
    # at the open extended prefix, so all those next probabilities are proportional
    # to the same B(x|cur). Exact maximization needs only the largest remaining B(x).
    for w,d in hist:
        if len(w)>L and w.startswith(u):seen.add(w[L])
    neg=[i for i in range(256) if i not in seen]
    rep=min(neg,key=lambda x:(-b[x],x)) if neg else None
    if rep is not None:seen.add(rep)
    s={x:M.continuation(st,bytes([x])) for x in seen}
    ar=min(seen,key=lambda x:(-s[x],x))
    if check:
        full=[M.continuation(st,bytes([x])) for x in range(256)]
        other=min(range(256),key=lambda x:(-full[x],x));assert ar==other
        if rep is not None:
            gains=[full[x]-math.log(b[x]) for x in neg];assert max(gains)-min(gains)<1e-9
        assert abs(sum(map(math.exp,full))-1)<1e-9
    return ar
def greedy(M,prompt,cap):
    a=b''
    while len(a)<cap:
        b=next_greedy(M,M.prefix(prompt+a));a+=bytes([b])
        if b==10:break
    return a
def main(ckpath,kinds):
    t=time.perf_counter();raw=open(ckpath,'rb').read();env=json.loads(raw);models=[];hashes={}
    for rec in env:
        if rec['kind'] not in kinds:continue
        buf=base64.b64decode(rec['blob']);sha=hashlib.sha256(buf).hexdigest();assert sha==rec['sha256'];obj=json.loads(gzip.decompress(buf));models.append((obj['module'],obj['base']));hashes[rec['kind']]=sha
    qs=z.groups('train',2,65536);cap=max(len(line) for q in qs for ex in q for line in ex.raw.splitlines(True))
    out={}
    for cp,bg in models:
        M=o.Scorer(cp,bg);probe=qs[0][0];s0=M.prefix(b'')
        for pref in (b'',probe.p,probe.p+b'4',probe.p+b'9f',probe.raw[:-3]):next_greedy(M,M.prefix(pref),True)
        reps={}
        for n in (2,4):
            gs=z.groups('development',n,65536);truth=whole=docs=genReal=genStem=genStop=wholegen=bn=an=0;L=LA=CE=margin=pgold=pvalid=0.
            for group in gs:
                wi=we=0
                for e in group:
                    st=M.prefix(e.p);prefix=M.continuation(s0,e.p);v=[M.continuation(st,a) for a in e.aa];i=e.aa.index(e.y);d=v[i]-v[1-i]
                    best=e.aa[0] if v[0]>v[1] else e.aa[1] if v[1]>v[0] else min(e.aa)
                    real=greedy(M,e.p,cap);wi+=int(best==e.y);we+=int(real==e.y);genStem+=int(real.startswith(e.y[:-1]));genStop+=int(real.endswith(b'\n'))
                    L-=prefix+v[i];LA-=v[i];margin+=d;CE+=max(0.,-d)+math.log1p(math.exp(-abs(d)));pgold+=math.exp(v[i]);pvalid+=sum(map(math.exp,v));bn+=len(e.raw);an+=len(e.y);docs+=1
                truth+=wi;whole+=wi==len(group);genReal+=we;wholegen+=we==len(group)
            reps[n]=dict(n=docs,full_bpb=L/bn/math.log(2),answer_bpb=LA/an/math.log(2),choice_bits=CE/docs/math.log(2),mean_signed_logit=margin/docs,choice_correct=truth,choice_all_four=whole,prob_complete_correct=pgold/docs,prob_either_legal=pvalid/docs,greedy_prefix=genStem,greedy_complete=genReal,greedy_all_four=wholegen,greedy_LF=genStop)
        out[cp['kind']]=reps
    print(json.dumps(dict(frozen_sha256=hashes,cap_train_max_line=cap,sparse_greedy_256_symbol_training_checks_per_model=5,results=out,wall_s=time.perf_counter()-t,synthetic_final_opened=False,n3_new_data_opened=False),indent=2))
if __name__=='__main__':main(*sys.argv[1:])