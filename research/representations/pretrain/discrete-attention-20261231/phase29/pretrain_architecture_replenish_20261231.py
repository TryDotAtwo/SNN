"""Replenishable causal associative address fit, full raw likelihood.
TRAIN source only in preflight; no reserve reader in this driver.
"""
import urllib.request,hashlib,re,math,struct,zlib,time,resource,json,base64,sys,bisect
from collections import Counter,defaultdict
import numpy as np
PAGE=4096;NBASE=262144;SHA='1907061a30e3bff28ac16e60462b5a51f61aad090a923c09318dc57f336ea124';URL='https://www.gutenberg.org/cache/epub/25852/pg25852.txt';LN2=math.log(2)
def var(n):
    a=[]
    while n>=128:a.append((n&127)|128);n>>=7
    return bytes(a+[n])
def load_train():
    d=urllib.request.urlopen(URL,timeout=30).read();assert len(d)==844962 and hashlib.sha256(d).hexdigest()==SHA
    p=re.search(rb'(?m)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n',d);q=re.search(rb'(?m)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK',d);assert p and q
    b=d[p.end():q.start()];assert len(b)>NBASE
    return b[:NBASE],b[NBASE:],hashlib.sha256(b).hexdigest()
def allpages(d):
    for i in range(0,len(d),PAGE):yield d[i:i+PAGE]
def patt(mask):
    return re.compile(b'['+b''.join(b'\\x%02x'%x for x in sorted(mask))+b']')
def atoms(page,pat):
    p=0
    for m in pat.finditer(page):q=m.end();yield p,q,page[p:q],True;p=q
    if p<len(page):yield p,len(page),page[p:],False
def maskfit(raw):
    from scipy.cluster.hierarchy import linkage
    a=np.asarray(list(sorted(set(raw))),np.int64);v=np.frombuffer(raw,np.uint8);C=np.bincount(v[:-1].astype(np.int64)*256+v[1:],minlength=65536).reshape(256,256).astype(float)
    X=np.concatenate([np.sqrt((C[a]+.5)/(C[a]+.5).sum(1,keepdims=True)),np.sqrt((C.T[a]+.5)/(C.T[a]+.5).sum(1,keepdims=True))],1)
    groups=[frozenset([int(x)])for x in a];L=linkage(X,method='ward')
    for i,j,_,n in L:groups.append(groups[int(i)]|groups[int(j)])
    A=set(a.tolist());M=set(groups[:-1])|{frozenset(A-set(g))for g in groups[:-1]};best=None
    def cost(c):
        return 8*(len(var(len(c)))+sum(len(var(len(k)))+len(k)+len(var(v)) for k,v in c.items()))+(math.lgamma(sum(c.values())+1)-sum(math.lgamma(n+1)for n in c.values()))/LN2
    for d in sorted(M,key=lambda x:(len(x),tuple(sorted(x)))):
        p=patt(d);c=Counter()
        for page in allpages(raw):c.update(v for i,j,v,b in atoms(page,p))
        net=cost(c)+8*(len(d)+1);t=(net,tuple(sorted(d)),sum(c.values()),len(c))
        if best is None or t<best:best=t
    return bytes(best[1]),dict(masks=len(M),ideal_stream_bits=best[0],segments=best[2],distinct=best[3])
def count_base(raw):
    tables={};cur={b'':list(range(len(raw)))};d=0
    while cur:
        nex={}
        for w,jj in cur.items():
            tables[w]=Counter(raw[j]for j in jj);tmp={}
            for j in jj:
                if j%PAGE>d:tmp.setdefault(raw[j-d-1],[]).append(j)
            for y,pos in tmp.items():
                if d<2 or len(pos)>=2:nex[bytes([y])+w]=pos
        d+=1;cur=nex
    return tables
def encode_base(tab,t):
    W=sorted(tab,key=lambda w:(len(w),w));ix={s:i for i,s in enumerate(W)};a=bytearray(b'WBX2')+bytes([t])+var(len(W))
    for w in W:
        if w:a.extend(var(ix[w[1:]])+bytes([w[0]]))
        c=tab[w];a.extend(var(len(c)))
        for y,n in sorted(c.items()):a.extend(bytes([y])+var(n))
    return b'WBZ2'+zlib.compress(bytes(a),9)
def gate_value(lr,t):
    if not t:return np.zeros_like(lr)
    return np.logaddexp(math.log1p(-t/256),math.log(t/256)+lr)
def fit_gate(lr):
    lr=np.asarray(lr,float)
    if not len(lr) or not np.any(lr>0.):return 0,0.
    L=0;H=255
    while L<H:
        m=(L+H)//2
        if float(np.sum(gate_value(lr,m+1)-gate_value(lr,m)))>0:L=m+1
        else:H=m
    return L,float(gate_value(lr,L).sum())
def base_trace(raw,tab):
    S={w:(v,sum(v.values()),len(v))for w,v in tab.items()};F=np.empty(len(raw));A=np.empty(len(raw))
    at=0;mx=0;peak=0
    for p in allpages(raw):
        H={};h=[]
        for i,y in enumerate(p):
            s=1/256.;a=1.;b=0.;r=0
            for d in range(i+1):
                k=p[i-d:i];c=S.get(k);u=H.get(k)
                if c:
                    cc,n,g=c;s=(cc.get(y,0)+g*s)/(n+g)
                if u:
                    cc,n=u;g=len(cc);z=g/(n+g);a*=z;b=(cc.get(y,0)+g*b)/(n+g)
                if u:
                    cc,n=u;cc[y]=cc.get(y,0)+1;u[1]+=1
                else:H[k]=[{y:1},1]
                r=d
                if not c and not u:break
            F[at]=s;A[at]=a*s+b;at+=1;mx=max(mx,r)
        peak=max(peak,len(H))
    t,g=fit_gate(np.log(A/F));law=F*(1-t/256)+A*t/256
    return np.log(law),t,dict(stat_nats=-float(np.log(F).sum()),adaptive_nats=-float(np.log(A).sum()),mixed_nats=-float(np.log(law).sum()),max_context=mx,online_contexts_peak=peak)
def events(raw,mask,byte_log):
    R=[];pat=patt(mask);P=np.concatenate([[0.],np.cumsum(byte_log)]);z=0
    for pg,p in enumerate(allpages(raw)):
        key=None
        for i,j,v,c in atoms(p,pat):
            R.append((pg,z+i,z+j,key,v,c));key=v[:-1] if c else None
        z+=len(p)
    assert z==len(raw)
    return R,np.asarray([P[j]-P[i]for pg,i,j,k,v,c in R])
def matches(v,s,c):return v==s if c else v.startswith(s)
def qlog(q):return math.log(q) if q else -math.inf
def native_trace(R,B):
    n=len(R);# candidate global recency counts broaden until no page has more complete events.
    maxpage=max(Counter(r[0] for r in R).values());W=[2**i for i in range(maxpage.bit_length())];W.append(0)
    G=np.zeros((len(W),n));I=np.zeros((2,n));keys=defaultdict(list);cross=defaultdict(lambda:[0,0.]);d={} ;a=None
    lastpg=-1
    for i,(pg,st,en,k,v,c) in enumerate(R):
        if pg!=lastpg:lastpg=pg;hist=[];occ=defaultdict(list);d={};last={};byv=defaultdict(set)
        m=len(hist);idx=occ.get(v,[]) if c else sorted(x for u,X in occ.items() if u.startswith(v)for x in X)
        for j,w in enumerate(W):
            if m:
                w=min(m,w or m);nn=len(idx)-bisect.bisect_left(idx,m-w);G[j,i]=qlog(nn/w)-B[i]
        if k is not None:
            keys[k].append(i)
            if k in d:
                C,N=d[k];z=C.get(v,0) if c else sum(n for w,n in C.items()if w.startswith(v));I[0,i]=qlog(z/N)-B[i];I[1,i]=(0. if matches(last[k],v,c)else -math.inf)-B[i]
            if c:alt=byv.get(v,())
            else:alt=set().union(*(v0 for w,v0 in byv.items()if w.startswith(v)))
            # Distinct opposite keys in earlier same-page copies. Each actual query appears at most once per candidate pair.
            for other in alt:
                if other!=k:
                    P=tuple(sorted((k,other)));cross[P][0]+=1;cross[P][1]+=max(0.,-B[i])+2*math.log(256)
            if c:
                C,N=d.setdefault(k,[Counter(),0]);C[v]+=1;d[k][1]+=1;last[k]=v;byv[v].add(k)
        if c:occ[v].append(m);hist.append(v)
    return W,G,I,keys,cross,maxpage
def compare_raw(B,lr,t):return B+gate_value(lr,t)
def addr_score(R,B,rows):
    a=np.zeros((2,len(rows)));old=-1
    for j,i in enumerate(rows):
        pg,st,en,k,v,c=R[i]
        if pg!=old:old=pg;C=Counter();N=0;last=None
        if N:
            z=C.get(v,0) if c else sum(n for w,n in C.items()if w.startswith(v));a[0,j]=qlog(z/N)-B[i];a[1,j]=(0. if matches(last,v,c)else -math.inf)-B[i]
        if c:C[v]+=1;N+=1;last=v
    ans=[(*fit_gate(v),m)for m,v in enumerate(a)];t,g,m=max(ans,key=lambda x:(x[1],-x[0],-x[2]))
    return (m,t,g,a)
def group_entry(kk,mode,t):
    return var(len(kk))+b''.join(var(len(k))+k for k in sorted(kk))+bytes([mode,t])
def head_pack(mask,w,t,md,g,groups):
    return b'ARM1'+bytes([len(mask)-1])+bytes(mask)+var(w)+bytes([t,md,g])+var(len(groups))+b''.join(group_entry(k,m,t)for k,m,t in sorted(groups,key=lambda a:a[0]))
def charge(n):return 8*LN2*n
def headfit(R,B,mask):
    st=time.perf_counter();W,G,I,keys,cross,maxpage=native_trace(R,B)
    # Global multi-scale baseline and learned raw copy choice.
    opts=[(*fit_gate(g),w,j)for j,(g,w)in enumerate(zip(G,W))]
    t,gg,w,j=max(opts,key=lambda x:x[1]-charge(len(var(x[2]))));P=B+gate_value(G[j],t)
    # Recompute identity conditional probability ratios from the same raw events relative to actual global baseline.
    # I was initialized zero on missing; detect actual query availability independently.
    A=np.zeros_like(I);available=np.zeros(len(R),bool);last={};pg=-1
    for i,r in enumerate(R):
        if r[0]!=pg:pg=r[0];last=set()
        k=r[3]
        if k is not None:
            available[i]=k in last
            if r[5]:last.add(k)
    A[:,available]=I[:,available]+(B[available]-P[available])[None,:]
    ans=[(*fit_gate(a),m)for m,a in enumerate(A)];g,ig,md=max(ans,key=lambda x:x[1])
    default=gate_value(A[md],g);rowsdict={k:np.asarray(v,np.int64)for k,v in keys.items()}
    local={};ov=[];baseline=ig
    for k,row in rowsdict.items():
        opt=[(*fit_gate(a),m)for m,a in enumerate(A[:,row])];u,v,m=max(opt,key=lambda x:x[1]);basev=float(default[row].sum());wire=len(group_entry((k,),m,u))
        selected=v-charge(wire)>basev;local[k]=(v,m,u,basev,wire,selected)
        if selected:ov.append(((k,),m,u));baseline+=v-basev
    cp0=head_pack(mask,w,t,md,g,[]);cp1=head_pack(mask,w,t,md,g,ov)
    # Candidate crossing test: exact sufficient generation condition for new matching mass under count/latest.
    # Use conservative bound to prioritize, not assert all opt over arbitrary aliases or headers.
    C=[]
    for (a,b),(n,upper) in cross.items():
        ra,rb=local[a],local[b];oldwire=(ra[4] if ra[5]else 0)+(rb[4]if rb[5]else 0);newwire=len(group_entry((a,b),0,0))
        slack=(0. if ra[5]else ra[0]-ra[3])+(0. if rb[5]else rb[0]-rb[3])
        k=upper+slack-charge(newwire-oldwire)
        if k>0:C.append((k,a,b,n,newwire-oldwire))
    C.sort(reverse=True);cand=[];evaln=0;visits=0;probestart=time.perf_counter()
    for upper,a,b,n,dwire in C:
        if time.perf_counter()-probestart>100:break # prior comparable CPU fit allocation; exact completeness not claimed.
        rows=np.sort(np.concatenate([rowsdict[a],rowsdict[b]]));m,u,v,arr=addr_score(R,P,rows);ra,rb=local[a],local[b];oldgain=(ra[0]if ra[5]else ra[3])+(rb[0]if rb[5]else rb[3]);delta=v-oldgain;net=delta-charge(dwire)
        if net>1e-8:cand.append((net,a,b,delta,dwire,m,u,n))
        evaln+=1;visits+=len(rows)
    # Read-only environment lacks networkx; deterministic greedy disjoint matching fallback.
    sel=[];changed=set()
    for c in sorted(cand,reverse=True):
        a,b=c[1:3]
        if a not in changed and b not in changed:sel.append(c);changed.update((a,b))
    groups=[x for x in ov if x[0][0] not in changed]+[((a,b),m,t)for v,a,b,d,dw,m,t,n in sel]
    cp2=head_pack(mask,w,t,md,g,groups);fine=baseline+sum(c[3]for c in sel)
    # Stronger cap-matched direct observable control: extra individ-gate entries allowed by actual learned alias head size.
    extra=[];room=max(0,len(cp2)-len(cp1));matchedbase=baseline
    for k,v in sorted(local.items(),key=lambda k:(k[1][0]-k[1][3])/k[1][4],reverse=True):
        gain,m,u,bv,c,yes=v
        if not yes and gain>bv and c<=room:extra.append(((k,),m,u));room-=c;matchedbase+=gain-bv
    cp_match=head_pack(mask,w,t,md,g,ov+extra)
    # Independent final full replay and attribution. Both models use same base/G head.
    def run_groups(groups):
        reported=P+default;prior_mass=0;delays=[];earlier_d=[];pc=Counter()
        for KK,m,u in groups:
            row=np.sort(np.concatenate([rowsdict[k]for k in KK]));_,_,_,arr=addr_score(R,P,row);new=P[row]+gate_value(arr[m],u);old=reported[row].copy();reported[row]=new
            if len(KK)>1:
                # Diagnostic only: first competing positive gain from true other-key old writes.
                q=Counter();last={};pg=-1
                for j,i in enumerate(row):
                    r=R[i];d,lo,hi,k,v,c=r
                    if d!=pg:pg=d;last={};q=Counter()
                    if c:
                        others=[z for (a,x),z in last.items()if a!=k and x==v]
                        if others:
                            lag=lo-max(others);delays.append(lag)
                            if new[j]>old[j]:earlier_d.append((lag,float(new[j]-old[j])))
                        q[v]+=1;last[k,v]=hi
                pc['groups']+=1
        return -float(reported.sum()),delays,earlier_d
    l1,_,_=run_groups(ov);l2,delays,win=run_groups(groups);lm,_,_=run_groups(ov+extra)
    assert abs(l1+float(P.sum())+baseline)<1e-6 and abs(l2+float(P.sum())+fine)<1e-6 and abs(lm+float(P.sum())+matchedbase)<1e-6
    sizes=[len(c)for c in (cp0,cp1,cp_match,cp2)]
    return dict(global_width=w,global_gate=t,identity_mode=md,identity_gate=g,max_page_events=maxpage,keys=len(keys),cross_pairs=len(cross),safe_candidate_bound_pass=len(C),evaluated_pairs=evaln,pair_event_visits=visits,unsearched=len(C)-evaln,positive_pair_proposals=len(cand),selected_alias_groups=len(sel),per_key_overrides=len(ov),
      raw_nats={'base':-float(B.sum()),'global':-float(P.sum()),'identity':-float(P.sum())-ig,'direct_local':l1,'direct_matched':lm,'alias_local':l2},head_wire_bytes=dict(zip(['identity','direct_local','direct_matched','alias_local'],sizes)),
      complete_cross_positive_events=len(win),cross_delay_max=max(delays,default=0),cross_delay_p50=float(np.median(delays)) if delays else None,cross_improved_delay_max=max((lag for lag,x in win),default=0),cross_improved_log_gain=sum(x for lag,x in win),
      cross_improved_beyond_base_context_count=sum(lag>8 for lag,x in win),negative_or_unidentified_scope='positive aliases not inferred semantic, complete-event attribution vs default exact identity (not local opt), cumulative shared head code actual',
      trained_sec=time.perf_counter()-st,cp_sha={k:hashlib.sha256(v).hexdigest() for k,v in zip(['identity','direct_local','direct_matched','alias_local'],[cp0,cp1,cp_match,cp2])}),[cp0,cp1,cp_match,cp2]
def main():
    st=time.perf_counter();raw,fit,sha=load_train();print(json.dumps(dict(kind='SOURCE',train_sha=sha,base_bytes=len(raw),fit_bytes=len(fit),sec=time.perf_counter()-st)),flush=True)
    mask,m=maskfit(raw);print(json.dumps(dict(kind='MASK',mask=list(mask),**m,wall=time.perf_counter()-st)),flush=True)
    T=count_base(raw);print(json.dumps(dict(kind='STATIC',contexts=len(T),depth=max(map(len,T)),wall=time.perf_counter()-st)),flush=True)
    B,t,b=base_trace(fit,T);cp=encode_base(T,t);print(json.dumps(dict(kind='BASE',cp=len(cp),sha=hashlib.sha256(cp).hexdigest(),blend=t,**b,wall=time.perf_counter()-st)),flush=True)
    R,v=events(fit,mask,B);out,cp1=headfit(R,v,mask);print(json.dumps(dict(kind='HEAD',source_bytes=len(fit),atoms=len(R),closed=sum(r[5]for r in R),base_wire=len(cp),base_bound=b,wall=time.perf_counter()-st,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**out),sort_keys=True),flush=True)
    # A parent-approved reserve evaluation can load actual portable CP; do not emit corpus text or large artifacts in the preflight result.
    if out['raw_nats']['direct_matched']-out['raw_nats']['alias_local'] > charge(len(cp1[3])-len(cp1[2])) and out['raw_nats']['direct_matched']>out['raw_nats']['alias_local']:
        print(json.dumps(dict(kind='POSITIVE',heads={k:base64.b64encode(v).decode()for k,v in zip(['identity','direct_local','direct_matched','alias_local'],cp1)},base_sha256=hashlib.sha256(cp).hexdigest())),flush=True)
if __name__=='__main__':main()
