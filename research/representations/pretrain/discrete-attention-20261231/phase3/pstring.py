"""Causal raw equality-history pointer comparator; no access to hidden relation or semantics.
import factorbench and factorfit (registered Factor protocol/BOS WB), Python 3 stdlib.
All language probabilities proper; output decisions for gate use exact rational comparisons."""
import base64,hashlib,json,math,resource,sys,time
from collections import Counter,defaultdict
from fractions import Fraction
import factorbench as f
import factorfit as z
D=4
def jb(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def word(c):return 48<=c<=57 or 65<=c<=90 or 97<=c<=122
def vint(i):
    s=bytearray()
    while i>127:s.append((i&127)|128);i>>=7
    s.append(i);return s
def tag(s):return base64.b64encode(s).decode()
def unt(s):return base64.b64decode(s)
def scans(doc,learn=False):
    book={};words=[];history=bytearray();u=b'';key=b'';start=True
    for t,x in enumerate(doc):
        ref=None
        if start:
            key=bytes(history)
            if learn:
                end=t
                while end<len(doc) and word(doc[end]):end+=1
                ref=book.get(doc[t:end],-1) if end>t else -1
        yield key,words,u,ref
        if word(x):u+=bytes([x]);start=False
        else:
            if u:
                if u not in book:book[u]=len(words);words.append(u)
                history.extend(vint(2*book[u]));u=b''
            history.extend(vint(2*x+1));start=True
def training_counts(ds):
    acc=defaultdict(Counter)
    for doc in ds:
        for key,_,__,ref in scans(doc,True):
            if ref is not None:acc[key][ref]+=1
    table={}
    for key,r in acc.items():
        N=sum(r.values());S=N+len(r); nz={i:v for i,v in r.items() if i>=0}
        if nz:table[key]=(S,nz)
    return table
def bonus(table,key,words,pref,x):
    row=table.get(key)
    if row is None:return 1,0,0
    den,weights=row;n=len(pref);h=m=0
    for i,c in weights.items():
        if not i<len(words):raise ValueError('invalid copy or mismatched canonical context')
        w=words[i]
        if n<len(w) and w.startswith(pref):
            m+=c;h+=c*(w[n]==x)
    return den,m,h
def gain_table(ds,B,T):
    G={k:[0. for _ in range(D+1)] for k in T}
    for doc in ds:
        for x,p,(key,ws,uu,_) in zip(doc,B.ps(doc),scans(doc)):
            den,m,h=bonus(T,key,ws,uu,x)
            if not m:continue
            delta=(h/p-m)/den
            for k in range(1,D+1):G[key][k]+=math.log1p(k/D*delta)
    return G
def record(key,item):
    den,cs=item
    return [tag(key),den,[[i,c] for i,c in sorted(cs.items())]]
def modelcode(R,T,k):return dict(format='pword-1',b=R,k=k,d=D,rows=[record(i,T[i]) for i in sorted(T)])
def best(R,T,G,cap):
    bestscore=-1e88;bestparams=None
    for k in range(D+1):
        empty=len(jb(modelcode(R,{},k)));limit=cap-empty+1 if cap is not None else None
        if limit is not None and limit<1:raise ValueError('base cannot fit in budget of this coding')
        choices=[(key,g[k],len(jb(record(key,T[key])))+1) for key,g in sorted(G.items()) if g[k]>0]
        if limit is None:keep=[a for a,_,_ in choices];score=math.fsum(g for a,g,w in choices)
        else:
            # Exact integer row-size knapsack; measured gain is binary64.
            vals={0:(0.,())}
            for key,g,weight in choices:
                if weight>limit:continue
                nxt=vals.copy()
                for w,(v,sel) in vals.items():
                    q=w+weight
                    if q<=limit and (q not in nxt or v+g>nxt[q][0]):nxt[q]=(v+g,sel+(key,))
                vals=nxt
            cost,(score,keep)=max(vals.items(),key=lambda m:(m[1][0],-m[0]))
        T2={key:T[key] for key in keep};candidate=modelcode(R,T2,k)
        if cap is not None:assert len(jb(candidate))<=cap
        if score>bestscore:bestscore=score;bestparams=(candidate,T2,score)
    return bestparams
def sigmoid_loss(y):return max(0.,-y)+math.log1p(math.exp(-abs(y)))
def eval_all(cp,T,groups,want_exact=False):
    B=z.WB(cp['b']);k=cp['k']
    def br(doc):
        past=(256,256);r0,n0,_=B.rows[()]
        for x in doc:
            a=2*r0.get(x,0)+1;den=2*n0+256
            for h in (past[1:],past):
                item=B.rows.get(h)
                if item:
                    row,nn,d=item;a,den=row.get(x,0)*den+d*a,(nn+d)*den
            yield a,den
            past=past[1:]+(x,)
    L=0.;LX=0.;mixed=[];correct=whole=0;nbytes=nans=0;P=[];Q=[];gqs=0
    for group in groups:
        solved=0;gqs+=1
        for ex in group:
            arr=[];seq_l=None
            for label in ex.aa:
                doc=ex.p+label;ans=Fraction(1);at=len(ex.p);lp=[]
                for j,(x,(a,b),(ki,ws,u,_)) in enumerate(zip(doc,br(doc),scans(doc))):
                    den,m,h=bonus(T,ki,ws,u,x);n=a*(D*den-k*m)+b*k*h;d=b*D*den
                    if label==ex.y:lp.append(math.log(n/d))
                    if j>=at:ans*=Fraction(n,d)
                if label==ex.y:
                    seq_l=math.fsum(lp);ans_l=math.fsum(lp[at:])
                arr.append(ans)
            truth=ex.aa.index(ex.y);yes=arr[truth];no=arr[1-truth]
            pred=ex.aa[0] if arr[0]>arr[1] else ex.aa[1] if arr[1]>arr[0] else min(ex.aa)
            solved+=int(pred==ex.y);P.append(yes);Q.append(no)
            mixed.append(math.log(float(yes/no)));L-=seq_l;LX-=ans_l
            nbytes+=len(ex.raw);nans+=len(ex.y)
        correct+=solved;whole+=int(solved==len(group))
    n=len(P);xloss=math.fsum(sigmoid_loss(v) for v in mixed)/n/math.log(2)
    if want_exact:
        # Integer products certify iff mean closed-set loss is strictly below one bit.
        ratios=[2*yes/(yes+no) for yes,no in zip(P,Q)]
        A=math.prod(q.numerator for q in ratios);Bden=math.prod(q.denominator for q in ratios)
        strict=A>Bden
    else:strict=None
    return dict(docs=n,quartets=gqs,correct=correct,all4=whole,binary_choice_bits=xloss,
                strict_below_one_bit_certified=strict,mean_signed_logit=math.fsum(mixed)/n,
                raw_full_bpb=L/nbytes/math.log(2),raw_answer_bpb=LX/nans/math.log(2),bytes=nbytes,answer_bytes=nans)
def main(out=None):
    begin=time.perf_counter();cpu=time.process_time();train=z.groups('train',2,65536);ds=[e.raw for q in train for e in q]
    R=z.fit_bg(ds);B=z.WB(R);t=time.perf_counter();T=training_counts(ds);G=gain_table(ds,B,T);common=time.perf_counter()-t
    report={};active=None;arts={}
    for name,cap in [('same-wire-cap',10520),('unrestricted',None)]:
        t=time.perf_counter();cp,T0,score=best(R,T,G,cap);choosetime=time.perf_counter()-t
        bits=jb(cp); result=eval_all(cp,T0,train,True)
        if active is None and result['strict_below_one_bit_certified']:active=name
        report[name]=dict(json_bytes=len(bits),sha=hashlib.sha256(bits).hexdigest(),learned_rows=len(T0),proposed_rows=len(T),
            raw_fit_gain_nats=score,mix_numerator=cp['k'],mix_denominator=D,selector_s=choosetime,training=result)
        arts[name]=(cp,T0,bits)
    dev={}
    if active:
        cp,T0,bits=arts[active]
        for n in (2,4):
            groups=z.groups('development',n,65536);dev[n]=dict(input_digest=z.digest(groups),figures=eval_all(cp,T0,groups,True))
        choice=active
    else:choice='same-wire-cap'
    if out:
        with open(out,'wb') as fp:fp.write(arts[choice][2])
    print(json.dumps(dict(source='raw TRAIN only; common generic alnum lexer; structurally distinct data-dependent table',
       train_input_digest=z.digest(train),costs=dict(shared_aux_fit_s=common,all_wall_s=time.perf_counter()-begin,all_cpu_s=time.process_time()-cpu,
        combined_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
       policies=report,primary_output_checkpoint=choice,development_opened_for=active,development=dev,synthetic_final_opened=False,CLUTRR_final_opened=False),indent=2))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else None)
