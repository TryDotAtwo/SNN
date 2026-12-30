"""Independent frozen layout vs nominal raw model audit. Reuses only earlier factor dev n2/n4.
Checks unassisted stochastic/greedy LF-complete answer vs unconstrained closed choice.
"""
import base64,gzip,hashlib,json,math,sys,time
import factorfit as z
import raw_marked_orbit as o
def next_greedy(M,st,check=False):
    v=M.distribution(st);ar=max(range(256),key=v.__getitem__)
    if check:
        direct=[math.exp(M.continuation(st,bytes([x]))) for x in range(256)]
        assert max(abs(x-y) for x,y in zip(v,direct))<1e-9 and abs(math.fsum(v)-1)<1e-9
        assert ar==max(range(256),key=direct.__getitem__)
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
        buf=base64.b64decode(rec['blob']);sha=hashlib.sha256(buf).hexdigest();assert sha==rec['sha'];obj=json.loads(gzip.decompress(buf));models.append((obj['module'],obj['base'],obj['marker']));hashes[rec['kind']]=sha
    qs=z.groups('train',2,65536);cap=max(len(line) for q in qs for ex in q for line in ex.raw.splitlines(True))
    out={}
    for cp,bg,mk in models:
        M=o.Scorer(cp,bg,mk);probe=qs[0][0];s0=M.prefix(b'')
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
    print(json.dumps(dict(frozen_sha256=hashes,cap_train_max_line=cap,all_symbol_256_direct_checks_per_model=5,results=out,wall_s=time.perf_counter()-t,synthetic_final_opened=False,n3_new_data_opened=False),indent=2))
if __name__=='__main__':main(*sys.argv[1:])