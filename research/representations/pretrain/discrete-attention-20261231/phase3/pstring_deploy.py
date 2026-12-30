"""Portable frozen P-word CPU inference and POST-HOC greedy generation audit on already used dev.
No options or target lengths fed to decoder. Full alphabet, deterministic smallest byte on ties.
Needs pstring.py (published training source), factorfit.py and factorbench.py.
"""
import hashlib,itertools,json,math,sys,time
import pstring as p
import factorfit as z
class Frozen:
    def __init__(self,cp):
        if cp['format']!='pword-1' or not 0<=cp['k']<=cp['d'] or cp['d']<=0:raise ValueError('invalid checkpoint')
        self.B=z.WB(cp['b']);self.k=cp['k'];self.d=cp['d']
        self.T={p.unt(i):(den,dict(cs)) for i,den,cs in cp['rows']}
    def logprobs(self,doc):
        out=[]
        for x,b,(key,ws,u,_) in zip(doc,self.B.ps(doc),p.scans(doc)):
            S,m,h=p.bonus(self.T,key,ws,u,x)
            out.append(math.log(b*(1-self.k*m/(self.d*S))+self.k*h/(self.d*S)))
        return out
    def next_vector(self,prefix):
        # Sentinel yields the next scan view, and is not consumed until after that yield.
        key,ws,u,_=next(itertools.islice(p.scans(prefix+b'\x00'),len(prefix),None))
        S,weights=self.T.get(key,(1,{}));v={};m=0
        for j,c in weights.items():
            w=ws[j]
            if len(u)<len(w) and w.startswith(u):
                b=w[len(u)];v[b]=v.get(b,0)+c;m+=c
        a=self.k/(self.d*S); h=(256,256)+tuple(prefix[-2:]);h=h[-2:]
        r,n,_=self.B.rows[()]; probs=[(r.get(x,0)+.5)/(n+128) for x in range(256)]
        for ctx in (h[1:],h):
            q=self.B.rows.get(ctx)
            if q:
                rr,nn,dd=q;probs=[(rr.get(x,0)+dd*b)/(nn+dd) for x,b in enumerate(probs)]
        return [(1-a*m)*b+a*v.get(x,0) for x,b in enumerate(probs)]
    def generate(self,prefix,limit):
        acc=b''
        while len(acc)<limit:
            probs=self.next_vector(prefix+acc)
            x=max(range(256),key=probs.__getitem__)
            acc+=bytes([x])
            if x==10:break
        return acc
def audit(path):
    raw=open(path,'rb').read();cp=json.loads(raw);C=Frozen(cp);B=Frozen(dict(cp,k=0,rows=[]))
    # Horizon is training-derived maximum line length INCLUDING LF of any complete raw line
    # anywhere (syntax lines included); no use of held-out answer lengths.
    train=z.groups('train',2,65536)
    cap=max(len(line) for q in train for ex in q for line in ex.raw.splitlines(True))
    findings={};t=time.perf_counter()
    for n in [2,4]:
        qs=z.groups('development',n,65536);entry={}
        for name,M in [('equality',C),('WB',B)]:
            exact=whole=total=stopped=goodprefix=0;ans_nll=full_nll=0.;an=bn=0
            for q in qs:
                qw=0
                for e in q:
                    rawdoc=e.raw;lp=M.logprobs(rawdoc);ans_nll-=math.fsum(lp[len(e.p):]);full_nll-=math.fsum(lp);bn+=len(rawdoc);an+=len(e.y)
                    y=M.generate(e.p,cap);qw+=int(y==e.y);goodprefix+=int(y.startswith(e.y[:-1]));stopped+=int(y.endswith(b'\n'));total+=1
                whole+=int(qw==len(q));exact+=qw
            entry[name]=dict(exact_byte_answers=exact,all_four_exact=whole,prefix_name_correct_ignoring_next_delimiter=goodprefix,documents=total,generated_LF=stopped,answers_bpb=ans_nll/an/math.log(2),full_bpb=full_nll/bn/math.log(2))
        findings[n]=entry
    out=dict(checkpoint_sha256=hashlib.sha256(raw).hexdigest(),training_derived_greedy_limit_bytes=cap,development=findings,post_hoc_diagnostic=True,synthetic_final_opened=False,wall_s=time.perf_counter()-t)
    print(json.dumps(out,indent=2))
if __name__=='__main__':audit(sys.argv[1])