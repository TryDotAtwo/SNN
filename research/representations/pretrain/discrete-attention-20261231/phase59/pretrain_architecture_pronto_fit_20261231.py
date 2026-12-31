
"""TRAIN-only byte all-span relation fit. Strict paired transport and
input-side graph support. Exact continuous readout upper and exact paid
grid when admitted; all unvisited menus remain unresolved.
"""
import base64,json,hashlib,time,math,heapq,resource,os,sys
from fractions import Fraction as F
from collections import defaultdict,Counter
from pretrain_architecture_active_raw_20261231 import ActiveDoc,Cap
from pretrain_architecture_raw_relation_fit_20261231 import Params,Tok,EndModel,CueParams,Paid,fit_readout,raw_base,put,get
from pretrain_architecture_structural_em_20261231 import ln_i
from pathlib import Path
def loadframe(path,sha,fields):
    z=Path(path).read_bytes();assert hashlib.sha256(z).hexdigest()==sha
    A={}
    for line in z.splitlines():
        o=json.loads(line);assert set(o)=={'id',*fields} and o['id'] not in A
        A[o['id']]=tuple(base64.b64decode(o[k],validate=True) for k in fields)
    return A
def ranges(docs,deadline,max_payload):
    # generalized SAM, raw interior end positions only. Same support mask
    # may contain different spellings, so only reject class, never merge laws.
    G=[{}];L=[0];P=[-1];M=[0];V=[0];E=[-1];seq=[];last=0
    def new(l,p=-1,tr=None):
        G.append({} if tr is None else tr.copy());L.append(l);P.append(p);M.append(0);V.append(0);E.append(-1);return len(G)-1
    def add(x,j=None,run=0):
        nonlocal last
        i=len(seq);seq.append(x);s=new(L[last]+1);p=last
        if j is not None:M[s]=1<<j;V[s]=run;E[s]=i
        while p>=0 and x not in G[p]:G[p][x]=s;p=P[p]
        if p<0:P[s]=0
        else:
            q=G[p][x]
            if L[p]+1==L[q]:P[s]=q
            else:
                c=new(L[p]+1,P[q],G[q]);P[q]=P[s]=c
                while p>=0 and G[p].get(x)==q:G[p][x]=c;p=P[p]
        last=s
    # Named upper: per potential state raw length + seven index words,
    # one dense support mask (actual Python overhead excluded).
    n=sum(len(w or b'')+1 for w in docs)
    if 2*n*(8*7+(len(docs)+7)//8)>max_payload:raise Cap('SAM named payload')
    for j,w in enumerate(docs):
        if time.monotonic()>deadline:raise Cap('SAM wall')
        for run,x in enumerate(w or b'',1):add(x,j,run)
        add(256)
    B=defaultdict(list);B[sum(1<<j for j,w in enumerate(docs) if w is not None)].append((0,0,-1))
    for s in sorted(range(1,len(G)),key=L.__getitem__,reverse=True):
        p=P[s];M[p]|=M[s];v=min(V[s],L[p])
        if v>V[p]:V[p]=v;E[p]=E[s]
        a=L[p]+1;b=min(V[s],L[s])
        if a<=b and M[s]:B[M[s]].append((a,b,E[s]))
    return B,seq,len(G)
def floor(x):return x.numerator//x.denominator
def ceil(x):return -floor(-x)
def interval(p):return tuple(float(x) for x in p.interval(16))
def off_wire(atoms,counts):
    return b'OFF1'+put(len(atoms))+b''.join(put(len(a))+a+put(counts[a]) for a in atoms)
def row_paid(atoms,counts):
    n=sum(counts.values());z=off_wire(atoms,counts)
    score=Paid(((F(counts[a],n+1)+raw_base(a)/F(n+1),counts[a]) for a in atoms),len(z))
    return z,score
def model_min(atoms,kind,g=b'',tok=None,active=True):
    # actual RPE1/RPF1 ABI lower for all positive b, all sigma<1, all
    # directions/roles; at least two bytes each row (K>=2, D>=2).
    tok=Tok() if tok is None else tok
    P=Params(tok,0,(1,0),0 if active else 1,0,cues={(0,g):1} if active else {},sigma=F(1,2))
    q=(1,1)+(0,)*(len(atoms)-1)
    return len(EndModel(atoms,1,kind,(q,q),P).pack())
class Bound:
    """Continuous tangent bound with exact rational individual rounding.
    H>=H0. At LP vertex (hit class a, fail class b), endpoint increments
    increase only class a contribution. Ignoring reserve is conservative.
    Scale chosen from N so total rounding error <1/8 natural-log unit.
    """
    def __init__(self,H,Y,K,counts,emp,inc,minwire):
        self.H=tuple(H);self.Y=tuple(Y);self.K=K;self.N=len(Y)
        self.M=1<<((16*self.N-1).bit_length());self.w=tuple(F(self.N,counts[y]) for y in Y)
        self.c0=[0]*K;self.c1=[0]*K
        for i,(h,a) in enumerate(zip(H,Y)):
            v=self.M*h*self.w[i];self.c0[a]+=floor(v);self.c1[a]+=ceil(v)
        self.ln2=ln_i(2,18)[0];self.emp=emp.interval(18)[1];self.inc=inc.interval(18)[0]
        self.minwire=minwire
    def bits(self,c0,c1):
        z=max([0]+[c1[a]-c0[b] for a in range(self.K) for b in range(self.K) if a!=b])
        return self.emp+F(z,self.M)/self.ln2
    def upper(self,add):return self.bits(self.c0,[a+b for a,b in zip(self.c1,add)])
    def increments(self,delta):
        return tuple(ceil(self.M*d*w) for d,w in zip(delta,self.w))
    def exacthit(self,H):
        lo=list(self.c0);hi=list(self.c1)
        for i,h in H.items():
            a=self.Y[i];v=self.M*(h-self.H[i])*self.w[i];lo[a]+=floor(v);hi[a]+=ceil(v)
        return self.bits(lo,hi)
    def mask(self,m,d):
        a=[0]*self.K
        while m:
            p=m&-m;i=p.bit_length()-1;m-=p;a[self.Y[i]]+=d[i]
        return tuple(a)
def masses(D,P):
    a,b=D.prior(P);S={k for k in a if k[0]==0};sa=sum(a[k] for k in S);sb=sum(b[k] for k in S)
    # H0 independent query draws, all other graph hits target in S;
    # local transition requires start in S. For global control no start requirement.
    same=sum(a[k]*b[k] for k in S)
    return sa*sb-same,sb-same
def specific(D,P,g):
    # literal query name incidence at every legal cue; use exact SAM identities
    # and endpoint existence, no all-span source materialization.
    a,b=D.prior(P);O=set();I=set()
    for p,q in D.occurrences(g):
        O.update((0,s,l) for s,l in D.sam.endkeys(p) if (0,s,l) in a)
        I.update((0,s,l) for s,l in D.sam.startkeys(q) if (0,s,l) in b)
    # default equal source/target endpoint prior, reversed direction same bound
    # Both directions may chain from either endpoint, so use their union
    # for the universal bound. Single-direction bounds are tighter but not
    # needed for this safe exclusion across the entire direction menu.
    U=O|I
    local=sum(a[k] for k in U)*sum(b[k] for k in U)-sum(a[k]*b[k] for k in U)
    glob=sum(b[k]*(1-a.get(k,0)) for k in U)
    return local,glob
def fits(start,deadline,cap):
    I=loadframe('prontoqa_train_inputs.jsonl','95ec8ddb6400bdbb4bf16f2a6e4f788a724d7d1e5af29c15c84ab7e2a320d789',('source','query'))
    A=loadframe('prontoqa_train_answers.jsonl','921928cb41f36a89cd6bcc29b11c4ead6de830f7599a3268e97116db85f13363',('answer',))
    assert set(I)==set(A) and len(I)==1000 and sum(sum(map(len,x)) for x in I.values())==320299
    keys=tuple(I);Yraw=tuple(A[k][0] for k in keys);atoms=tuple(sorted(set(Yraw)));K=len(atoms);assert K>=2
    C=Counter(Yraw);Y=tuple(atoms.index(y) for y in Yraw);counts=Counter(Y)
    # Current minimum-wire proof uses actual binary answer bank.
    assert K==2
    prod_bits=8*sum(sum(map(len,x)) for x in I.values())
    slot=sys.getsizeof(F(0))+2*sys.getsizeof(0)+sys.getsizeof(())
    off,paid=row_paid(atoms,C)
    emp=Paid(((F(v,len(keys)),v) for v in C.values()),0)
    # Exact finite dyadic OFF row menu with cost lower and row-count/work
    # cap derived from input record count; empirical explicit counts strong.
    for b in range(1,(len(keys)+1).bit_length()+1):
        if math.comb((1<<b)-1+K,K)>len(keys):break
        z=fit_readout(atoms,b,'off',None,Yraw,max_pairs=len(keys),max_product_bits=prod_bits,max_score_precision=64,max_gcd_checks=len(keys)**2)
        if z['status']=='exact' and z['paid'].compare(paid)>0:off=z['model'].pack();paid=z['paid']
    # minimum physical code exact. Unconstrained likelihood at most1.
    tok=Tok();minimum=model_min(atoms,'multi',b'',tok)
    t36=Tok.unpack(bytes.fromhex('544f4b31246d7080027581027375820269736573830285022e20870245840220208902636883028a0282028502880276618b0288028f026172910265209202930220860294028d0294028e026597027298027990022099022082028a026e6f9d02749e022061206a6f8c02a0023a20'))
    tok_min=model_min(atoms,'multi',b'',t36)
    print(json.dumps(dict(stage='off',counts=sorted(C.values()),label_lengths=sorted(map(len,atoms)),wire=len(off),hex=off.hex(),paid=interval(paid),emp=interval(emp),min_byte=minimum,min_tok=tok_min,tok_excluded=F(-8*tok_min)<paid.interval(18)[0],wall=time.monotonic()-start)),flush=True)
    if F(-8*minimum)<paid.interval(18)[0]:return dict(status='all_raw_universal_excluded')
    D=[];H0=[];dl=[];dg=[];P=Params(tok,0,(1,0),0,0,sigma=F(1,2))
    for k in keys:
        if time.monotonic()>deadline:raise Cap('doc preparation wall')
        Q=ActiveDoc(*I[k]);D.append(Q);H0.append(Q.same(P));l,g=masses(Q,P);dl.append(l);dg.append(g)
    B=Bound(H0,Y,K,counts,emp,paid,minimum)
    l=B.increments(dl);g=B.increments(dg);allm=(1<<len(keys))-1
    lb=B.upper(B.mask(allm,l));gb=B.upper(B.mask(allm,g));zer=B.exacthit({})
    # global default-positive graphs can have no explicit cue; use their
    # smaller ABI fee. Local positive/default0 all cues same upper.
    min0=model_min(atoms,'multi',active=False)
    print(json.dumps(dict(stage='universal',zero_paid_upper=float(zer-8*min0),local_paid_upper=float(lb-8*min0),global_paid_upper=float(gb-8*min0),off_lower=float(B.inc),min_no_cue=min0,wall=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
    # If entire unrestricted fixed endpoint graph fails, no need any cue.
    if max(lb,gb)-8*min0<B.inc:
        return dict(status='all_fixed_endpoint_graphs_excluded',wall=time.monotonic()-start)
    # Source-side legal-gap ranges. Retain only strict unresolved upper.
    R,seq,ns=ranges([Q.source[1:-1] if len(Q.source)>=2 else None for Q in D],deadline,cap)
    H=[];masks=spells=0;reject=0;best_upper=None
    fee={}
    def mf(n):
        if n not in fee:fee[n]=model_min(atoms,'multi',bytes(n),tok)
        return fee[n]
    for m,rr in R.items():
        if time.monotonic()>deadline:raise Cap('support bound wall')
        u=max(B.upper(B.mask(m,l)),B.upper(B.mask(m,g)))
        for a,b,e in rr:
            p=mf(a)
            if u-8*p<B.inc:reject+=b-a+1;continue
            # code monotone in literal length. exact ULEB + byte payload
            lo=a;hi=b
            while lo<hi:
                mid=(lo+hi+1)//2
                if u-8*mf(mid)>=B.inc:lo=mid
                else:hi=mid-1
            reject+=b-lo;spells+=lo-a+1
            H.append((-u+8*p,a,lo,e,m))
    heapq.heapify(H);print(json.dumps(dict(stage='support',sam_states=ns,support_masks=len(R),survivor_ranges=len(H),survivor_spellings=spells,rejected_spellings=reject,wall=time.monotonic()-start)),flush=True)
    del R
    # Each cue scored only if input + endpoint interval can pay. Explore
    # one shared direction first and both separately, no guessed length cutoff.
    done=specific_excluded=graph_trials=exact_rows=unknown=0;best=paid;bestcp=off;bestkind='off';routes=Counter();total_proxy=0
    # Per-candidate precision row menu <= number of observed docs; larger
    # grids unresolved unless continuous bound excludes. Stop by actual wall.
    bitrows=[]
    for b in range(1,(len(keys)+1).bit_length()+1):
        if math.comb((1<<b)-1+K,K)**2>len(keys):break
        bitrows.append(b)
    # Primary menu sigma values induced by feasible readout precision, plus
    # exact bound across all sigma. Test sigma in ascending denominator order.
    sig=sorted({F(t,1<<b) for b in bitrows for t in range(1,1<<b)})
    while H and time.monotonic()<deadline:
        neg,a,b,e,m=heapq.heappop(H)
        if -neg<B.inc:
            reject+=b-a+1;continue
        w=b'' if a==0 else bytes(seq[e-a+1:e+1]);done+=1
        if a<b:
            # each added literal byte raises actual code price >=1B
            heapq.heappush(H,(neg+8,a+1,b,e,m))
        ids=[];v=m
        while v:
            p=v&-v;ids.append(p.bit_length()-1);v-=p
        L=[0]*K;G=[0]*K
        for i in ids:
            if time.monotonic()>deadline:break
            dl,dg=specific(D[i],P,w);aa=Y[i];L[aa]+=ceil(B.M*dl*B.w[i]);G[aa]+=ceil(B.M*dg*B.w[i])
        else:
            if max(B.upper(L),B.upper(G))-8*model_min(atoms,'multi',w,tok)<B.inc:
                specific_excluded+=1;continue
            # Actual sparse graph candidate from same finite low-bit grid.
            # Declared proxy is number of elementary rational operations;
            # cap derived from memory payload and residual wall via checking
            # before each document, not claimed as physical hard runtime.
            for direction in ((1,0),(0,1),(1,1)):
                if time.monotonic()>deadline:break
                cue={(r,w):1 for r,x in enumerate(direction) if x}
                for sigma in sig:
                    if time.monotonic()>deadline:break
                    p=Params(tok,0,direction,0,0,cues=cue,sigma=sigma)
                    hs={k:{} for k in ('one','global','multi')}
                    complete=True
                    for i in ids:
                        if time.monotonic()>deadline:complete=False;break
                        try:
                            q=D[i].prepare(p,max_incidence=cap//slot,max_join_products=cap//slot,max_edge_products=cap//slot)
                            hs['one'][i]=q.direct();hs['global'][i]=q.global_hit()
                            z=q.multi(max_solve_cells=cap//slot,max_solve_proxy=cap//slot,max_factor_cells=cap//slot)
                            hs['multi'][i]=z['hit'];total_proxy+=z['work'];routes[z['route']]+=1
                        except Cap:complete=False;unknown+=1;break
                    if not complete:continue
                    graph_trials+=1
                    for k,h in hs.items():
                        if B.exacthit(h)-8*model_min(atoms,k,w,tok)<B.inc:continue
                        full=tuple(h.get(i,H0[i]) for i in range(len(keys)))
                        for b0 in bitrows:
                            if time.monotonic()>deadline:break
                            z=fit_readout(atoms,b0,k,full,Yraw,p,max_pairs=len(keys),max_product_bits=prod_bits,max_score_precision=64,max_gcd_checks=len(keys)**2)
                            if z['status']!='exact':unknown+=1;continue
                            exact_rows+=z['pair_count']
                            if z['paid'].compare(best)>0:
                                best=z['paid'];bestcp=z['model'].pack();bestkind=k;B.inc=best.interval(18)[0]
                                print(json.dumps(dict(stage='positive',kind=k,wire=len(bestcp),hex=bestcp.hex(),paid=interval(best),wall=time.monotonic()-start)),flush=True)
        if time.monotonic()>deadline:break
    return dict(status='declared_menu_partial' if H or unknown or time.monotonic()>=deadline else 'declared_cue_precision_menu_complete',cues_started=done,specific_excluded=specific_excluded,unvisited_ranges=len(H),graph_trials=graph_trials,exact_row_pairs=exact_rows,unknown=unknown,proxy=total_proxy,routes=routes,bestkind=bestkind,bestwire=len(bestcp),besthex=bestcp.hex(),bestpaid=interval(best),wall=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def main(start,deadline):
    cap=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024//2
    try:r=fits(start,deadline,cap)
    except Cap as e:r=dict(status='unresolved_cap',reason=repr(e),wall=time.monotonic()-start)
    print(json.dumps(dict(stage='final',cap=cap,**r)),flush=True)

