"""One fresh source all-span native combined baseline + neutral content moment preflight.
No literal anchors, no task labels, no old evaluation. Proper finite page prefix likelihood and censor moments.
"""
import numpy as np,math,time,json,hashlib,urllib.request,re,resource,base64
from collections import defaultdict,Counter
from pretrain_architecture_replenish_20261231 import count_base,base_trace,encode_base,allpages,PAGE
from pretrain_architecture_unsegmented_20261231 import lcp_matrix,logsum,fit_simplex,fit_stop
WINDOWS=[1<<i for i in range(PAGE.bit_length())];M=4+len(WINDOWS);K=256+65536
def source_content():
    url='https://www.gutenberg.org/cache/epub/1727/pg1727.txt';d=urllib.request.urlopen(url,timeout=30).read();assert hashlib.sha256(d).hexdigest()=='b167ce5e348bf805dfe4355dff2eae5c2e522b11cce003a6f98bb65a753bbc69';p=re.search(rb'(?m)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n',d);q=re.search(rb'(?m)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK',d);assert p and q
    r=d[p.end():q.start()];a,b=r[:262144],r[262144:278528];assert len(a)==262144 and len(b)==16384 and hashlib.sha256(b).hexdigest()=='8797adef939418ee8e9181369ae1dcee4df7f1edef0fe501ad11050e8624bbd4'
    return a,b,dict(raw_size=len(d),raw_sha256=hashlib.sha256(d).hexdigest(),body_size=len(r),body_sha256=hashlib.sha256(r).hexdigest(),base_sha256=hashlib.sha256(a).hexdigest(),fit_sha256=hashlib.sha256(b).hexdigest(),base_bytes=len(a),fit_bytes=len(b),url=url)
def allspan_graph(raw,B):
    b,LCP=lcp_matrix(raw);n=len(b);old=np.zeros(n+1,np.uint16);R=[];qkey=[];P=np.r_[0.,np.cumsum(B)];stat=Counter()
    for t in range(n):
        if not t:R.append((np.zeros((M,0)),np.zeros((M,0)),np.arange(0),np.zeros(0,bool),np.zeros(0),np.zeros(M,bool)));qkey.append(0);continue
        k=np.zeros_like(old);k[1:]=np.where(b[t-1]==b,old[:-1]+1,0);old=k;e=np.flatnonzero(k[1:t])+1;m=int(k[e].max())if len(e)else 0;qkey.append(m)
        p=np.arange(t);L=np.minimum(LCP[t,:t].astype(np.int64),t-p);dmax=int(L.max());N=np.zeros((M,dmax));F=N.copy();avail=np.ones(M,bool);avail[:4]=bool(m);force=L==t-p
        def fill(i,l,p,w):
            if not dmax:return
            h=np.bincount(l,weights=w,minlength=dmax+1);f=np.bincount(l[l==t-p],weights=w[l==t-p],minlength=dmax+1);N[i]=np.cumsum(h[::-1])[::-1][1:];F[i]=f[1:]
        if m:
            x=k[e].astype(np.int64);C=np.bincount(x,minlength=m+1);D=np.cumsum(C[::-1])[::-1];u=np.r_[0.,np.cumsum(1./D[1:])]/m
            W=[u[x],(x==m).astype(float)/C[m],np.diff(np.r_[0,np.maximum.accumulate(x[::-1])])[::-1]/m,np.eye(1,len(e),np.flatnonzero(x==m)[-1])[0]]
            for i,w in enumerate(W):fill(i,L[e],e,w)
        for j,w in enumerate(WINDOWS,4):
            z=min(t,w);fill(j,L[-z:],p[-z:],np.full(z,1/z))
        ds=np.arange(1,dmax+1);R.append((N,F,ds,ds==n-t,P[t+ds]-P[t],avail));stat['positive_any_length_edges']+=dmax;stat['starts']=t+1
        stat['all_span_old_matching_starts']+=int((L>0).sum());stat['all_possible_start_positions']+=t;stat['direct_available_starts']+=bool(m)
    return dict(raw=raw,B=-float(B.sum()),rows=R,query=np.asarray(qkey),LCP=LCP,stats=stat)
def row_eval(row,q,h):
    N,F,ds,term,z,avail=row;q=np.asarray(q);ha=np.r_[np.repeat(h[0]/256,4),np.repeat(h[1]/256,len(WINDOWS))]
    b=int(q[0]+q[1:][~avail].sum())
    if not len(ds):return math.log(b/256),np.zeros(0),np.zeros((M,0)),np.zeros((M,0))
    raw=np.maximum(F,N*0)+ha[:,None]*np.maximum(N-F,0.);raw[:,term]=N[:,term]
    with np.errstate(divide='ignore',invalid='ignore'):
        x=np.log(q[1:,None]/256)+np.log(raw)+(ds[None,:]-1)*np.log1p(-ha[:,None])-z[None,:];p=np.logaddexp.reduce(x,axis=0)
    return math.log(b/256),p,x,raw
def forward_comb(G,q,h,posterior=False,trace=False):
    R=G['rows'];n=len(R);a=np.full(n+1,-math.inf);a[0]=0.;cache=[]
    for t,row in enumerate(R):
        b,p,x,r=row_eval(row,q,h);a[t+1]=np.logaddexp(a[t+1],a[t]+b)
        if len(p):a[t+row[2]]=np.logaddexp(a[t+row[2]],a[t]+p)
        if posterior:cache.append((b,p,x,r))
    Z=float(a[-1]);loss=G['B']-Z
    if not posterior:return loss
    beta=np.full(n+1,-math.inf);beta[-1]=0.;C=np.zeros(M+1);S=np.zeros(2);U=S.copy();L=Counter();Q=[]
    q=np.asarray(q);ha=np.r_[np.repeat(h[0]/256,4),np.repeat(h[1]/256,len(WINDOWS))]
    for t in range(n-1,-1,-1):
        row=R[t];b,p,x,raw=cache[t];N,F,ds,term,z,avail=row;bb=b+beta[t+1];cp=math.exp(a[t]+bb-Z);b0=q.copy();b0[1:][avail]=0;C+=cp*b0/b0.sum();v=np.zeros((M,0))
        if len(ds):
            w=beta[t+ds];bb=np.logaddexp(bb,logsum(p+w));v=np.exp(a[t]+x+w[None,:]-Z);C[1:]+=v.sum(1)
            with np.errstate(divide='ignore',invalid='ignore'):st=np.divide(ha[:,None]*np.maximum(N-F,0),raw,out=np.zeros_like(N),where=raw>0)
            st[:,term]=0.
            for j,A in enumerate((slice(0,4),slice(4,None))):
                S[j]+=float((v[A]*st[A]).sum());U[j]+=float((v[A]*(ds-1)[None,:]).sum())
            L['global_expected_bytes']+=float((v[4:]*ds[None,:]).sum());L['global_len_ge8']+=float(v[4:,ds>=8].sum());L['global_native_events']+=float(v[4:].sum());L['suffix_expected_bytes']+=float((v[:4]*ds[None,:]).sum())
        beta[t]=bb
        if trace:Q.append((math.exp(a[t]+bb-Z),v))
    assert abs(beta[0]-Z)<1e-8
    return loss,C,S,U,L,Q[::-1]if trace else None
def score_comb(G,q,h,trace=False,posterior=False):
    if not posterior:return sum(forward_comb(g,q,h)for g in G)
    loss=0.;C=np.zeros(M+1);S=np.zeros(2);U=S.copy();stat=Counter();Q=[]
    for g in G:
        l,c,s,u,z,r=forward_comb(g,q,h,True,trace);loss+=l;C+=c;S+=s;U+=u;stat.update(z)
        if trace:Q.append(r)
    return loss,C,S,U,stat,Q
def pack_comb(q,h,family):
    return b'USA1'+bytes(q[1:5])+bytes([h[0]])if family=='direct'else b'GSA1'+bytes(q[1:])+bytes(h)
def fit_comb(G,allow,budget,incumbent=None,family='combined'):
    t=time.perf_counter();q=[0]*(M+1);ss=256//len(allow);rest=256%len(allow)
    for i,k in enumerate(allow):q[k]=ss+int(i<rest)
    h=[128,128];off=[256]+[0]*M;best=score_comb(G,off,[0,0]);bestq=off;besth=[0,0]
    if incumbent:
        p,w=incumbent;z=score_comb(G,p,w)
        if z<best:best=z;bestq=p;besth=w
    logs=[];reason='wall'
    while time.perf_counter()-t<budget:
        loss,C,S,U,V,_=score_comb(G,q,h,posterior=True);newq0=fit_simplex([C[k]for k in allow]);newq=[0]*(M+1)
        for k,v in zip(allow,newq0):newq[k]=v
        newh=[fit_stop(s,u)for s,u in zip(S,U)]
        if loss<best:best=loss;bestq=q;besth=h
        logs.append(dict(q=q,h=h,loss=loss,posterior=V,wall=time.perf_counter()-t))
        if newq==q and newh==h:reason='stationary tickets';break
        z=score_comb(G,newq,newh)
        if z>loss+1e-8:reason='rejected numerical true replay';break
        if z<best:best=z;bestq=newq;besth=newh
        if z>=loss-1e-8:reason='tie';break
        q,h=newq,newh
    cp=pack_comb(bestq,besth,family)
    return bestq,besth,dict(family=family,q=bestq,h=besth,loss=best,wire=len(cp),cp_b64=base64.b64encode(cp).decode(),cp_sha256=hashlib.sha256(cp).hexdigest(),iterations=len(logs),stop_reason=reason,fit_sec=time.perf_counter()-t,last_posterior=logs[-1]['posterior'] if logs else {},logs=logs)
def feat_arrays(raw):
    a=np.frombuffer(raw,np.uint8).astype(np.int64);return (a,256+a[:-1]*256+a[1:])
def moment_preflight(G,q,h,internals=False):
    st=time.perf_counter();loss,C,ss,fail,V,trace=score_comb(G,q,h,True,True)
    P0=np.zeros(K);T0=P0.copy();Pq=P0.copy();Tq=P0.copy();Gq=P0.copy();occq=np.zeros(K,np.int64);nquery=0;termcells=0;h=h[1]/256;z=1-h;pglobal=sum(q[5:])/256
    for page,post in zip(G,trace):
        raw=page['raw'];n=len(raw);ids=feat_arrays(raw);LCP=page['LCP'];occ={}
        for a in ids:
            for f in np.unique(a):occ[int(f)]=np.flatnonzero(a==f)
        # Unconditional prior coverage geometric range updates and exact terminal latent continuation.
        const=[np.zeros(n+1)for _ in ids];exp=[np.zeros(n+1)for _ in ids];slope=[np.zeros(n+1)for _ in ids];PD=[np.zeros(n+1)for _ in ids];PT=[np.zeros(n+1)for _ in ids]
        for t,((boundary,v),row) in enumerate(zip(post,page['rows'])):
            if not t:continue
            N,F,ds,ter,sp,avail=row;Gv=v[4:];lam=Gv.sum(axis=1);Q=[];l=int(page['query'][t]);Q=set(int(x)for x in ids[0][t-l:t]);
            if l>=2:Q.update(map(int,ids[1][t-l:t-1]))
            if Q:
                nquery+=1
                for f in Q:occq[f]+=1;Gq[f]+=float(lam.sum())-boundary*pglobal
            for j,w in enumerate(WINDOWS):
                a=float(lam[j]);W=min(w,t);l0=t-W
                if not a:continue
                for ell in (1,2):
                    r=t-ell
                    if r<l0:continue
                    if h:
                        b=a*z**(ell-1)/(W*h);const[ell-1][l0]+=b;const[ell-1][r+1]-=b;exp[ell-1][l0]-=b*z;exp[ell-1][r+1]+=b*z**(r-l0+2)
                    else:
                        b=a/W;slope[ell-1][l0]+=b;slope[ell-1][r+1]-=b;const[ell-1][l0]+=b*(1-l0);const[ell-1][r+1]-=b*(1-l0)
                for f in Q:
                    ell=1 if f<256 else 2;v0=occ[f];J=v0[np.searchsorted(v0,l0):np.searchsorted(v0,t-ell,side='right')]
                    if len(J):
                        v1=z**(ell-1)*(1-np.power(z,J-l0+1))/(W*h)if h else (J-l0+1)/W
                        Pq[f]+=a*float(v1.sum())
            # Complete nonterminal matched global spans: actual emitted raw spelling gives exact feature counts.
            mass=Gv.sum(axis=0);mt=mass.copy();mt[ter]=0.
            for d,m0 in zip(ds,mt):
                if not m0:continue
                for ell in (1,2):
                    if d>=ell:PD[ell-1][t]+=m0;PD[ell-1][t+d-ell+1]-=m0
            tail=np.r_[np.cumsum(mt[::-1])[::-1],0.]
            if Q:
                for ell in (1,2):
                    for j in range(t,min(t+len(ds)-ell+1,len(ids[ell-1]))):
                        f=int(ids[ell-1][j]);d=j+ell-t
                        if f in Q:Tq[f]+=tail[d-1]
            # Last observed event may be strict pending; integrate full old captured value tail, not zero-pad.
            if len(ds)and np.any(ter):
                d=int(ds[ter][0])
                for j,w in enumerate(WINDOWS):
                    a=float(Gv[j,ter].sum());W=min(w,t);l0=t-W
                    if not a:continue
                    E=np.arange(l0,t);E=E[(t-E>=d)&(LCP[t,E]>=d)];assert len(E)>0
                    for p in E:
                        for ell in (1,2):
                            i=np.arange(p,t-ell+1);p0=np.maximum(0,i+ell-p-d);v0=(a/len(E))*np.power(z,p0);PT[ell-1][i]+=v0
                            if Q:
                                f0=ids[ell-1][i]
                                for f in Q:
                                    if (f<256)!=(ell==1):continue
                                    Tq[f]+=float(v0[f0==f].sum())
                        termcells+=1
        for j in (0,1):
            k=len(ids[j]);a=np.cumsum(const[j]);b=np.cumsum(slope[j]);q0=a+b*np.arange(n+1);y=0.
            for i,x in enumerate(exp[j]):y=z*y+x;q0[i]+=y
            val=q0[:k];assert np.min(val)>-1e-8;P0+=np.bincount(ids[j],weights=val,minlength=K);T0+=np.bincount(ids[j],weights=(np.cumsum(PD[j])+PT[j])[:k],minlength=K)
    A=(Tq-Pq)*math.log(2);B=(T0-P0)*math.log(2);Gq*=math.log(2);ids=np.flatnonzero(occq);out=[]
    for f in ids:
        w=(bytes([int(f)])if f<256 else int(f-256).to_bytes(2,'big'));cost=8*math.log(2)*(7+len(w))
        out.append(dict(pattern_hex=w.hex(),length=len(w),query_sites=int(occq[f]),content_slope_nats=float(A[f]),unconditional_slope_nats=float(B[f]),gate_slope_nats=float(Gq[f]),wire_bytes=7+len(w),one_step_EM_tangent_net=float(abs(A[f])-cost),prior_q=float(Pq[f]),posterior_q=float(Tq[f])))
    out.sort(key=lambda x:x['one_step_EM_tangent_net'],reverse=True)
    if internals:return P0,T0,Pq,Tq,Gq,occq
    return dict(baseline_loss=loss,queries_with_repeat_key=nquery,actual_feature_candidates=len(out),terminal_latent_start_cells=termcells,global_posterior=V,content_tangent_paid_candidates=sum(x['one_step_EM_tangent_net']>0 for x in out),query_specific_dominates_both_slopes_and_price=sum(x['one_step_EM_tangent_net']>0 and abs(x['content_slope_nats'])>max(abs(x['unconditional_slope_nats']),abs(x['gate_slope_nats']))for x in out),strongest_top10=out[:10],whole_moment_sec=time.perf_counter()-st,scope='neutral EM gradient/one-coordinate tangent only, not full candidate marginal fit or universal impossibility')
def main():
    t=time.perf_counter();a,b,s=source_content();print(json.dumps(dict(kind='SOURCE',**s)),flush=True);tab=count_base(a);B,k,c=base_trace(b,tab);base=encode_base(tab,k);print(json.dumps(dict(kind='BASE',wire=len(base),cp_sha256=hashlib.sha256(base).hexdigest(),blend=k,contexts=len(tab),depth=max(map(len,tab)),**c,wall=time.perf_counter()-t)),flush=True)
    G=[allspan_graph(b[i:i+PAGE],B[i:i+PAGE])for i in range(0,len(b),PAGE)];st=Counter()
    for g in G:st.update(g['stats'])
    print(json.dumps(dict(kind='GRAPH',**st,wall=time.perf_counter()-t)),flush=True)
    q,h,D=fit_comb(G,list(range(5)),30.,family='direct');print(json.dumps(dict(kind='DIRECT',**{k:v for k,v in D.items()if k!='logs'})),flush=True)
    qq,hh,C=fit_comb(G,list(range(M+1)),40.,(q,h),family='combined');print(json.dumps(dict(kind='COMBINED',**{k:v for k,v in C.items()if k!='logs'})),flush=True)
    if sum(qq[5:]):v=moment_preflight(G,qq,hh);print(json.dumps(dict(kind='MOMENT',**v,wall_total=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
    else:print(json.dumps(dict(kind='MOMENT',global_off=True,scope='no active neutral all-span launch in actual baseline; no content reweight evidence',wall_total=time.perf_counter()-t)),flush=True)
    return G,(q,h,D),(qq,hh,C)

def tiny_moment():
    raw=b'abaabbabaab';n=len(raw);G=[allspan_graph(raw,np.full(n,math.log(1/256)))];q=[0]*(M+1);q[0]=128;q[5]=32;q[7]=48;q[-1]=48;h=[128,160];ha=h[1]/256;z=1-ha;p=score_comb(G,q,h,True,True)[-1][0];P0,T0,Pq,Tq,Gq,oq=moment_preflight(G,q,h,True);a=np.zeros(K);b=a.copy();c=a.copy();d=a.copy();e=a.copy()
    def counts(w):
        x,y=feat_arrays(w);return np.bincount(np.r_[x,y],minlength=K).astype(float)
    for t,(bd,rr)in enumerate(p):
        if not t:continue
        l=int(G[0]['query'][t]);x,y=feat_arrays(raw[t-l:t]);F=set(map(int,np.r_[x,y]));Q=list(F);Gv=rr[4:];e[Q]+=float(Gv.sum())-bd*sum(q[5:])/256
        for j,W in enumerate(WINDOWS):
            lam=float(Gv[j].sum());m=min(t,W);atoms=[]
            if not lam:continue
            for p0 in range(t-m,t):
                for c0 in range(p0+1,t+1):
                    w=z**(c0-p0-1)*(1 if c0==t else ha)/m;Y=raw[p0:c0];k=counts(Y);atoms.append((Y,w,k));a+=lam*w*k;c[Q]+=lam*w*k[Q]
            assert abs(sum(w for Y,w,k in atoms)-1)<1e-9
            for i,m0 in enumerate(Gv[j]):
                if not m0:continue
                ds=i+1;v=raw[t:t+ds];terminal=t+ds==n;A=[(w,k)for Y,w,k in atoms if (Y.startswith(v)if terminal else Y==v)]
                D=sum(w for w,k in A);assert D
                for w,k in A:b+=m0*w/D*k;d[Q]+=m0*w/D*k[Q]
    errs=[float(np.max(abs(u-v)))for u,v in zip((a,b,c,d,e*math.log(2)),(P0,T0,Pq,Tq,Gq))];assert max(errs)<1e-10,errs
    return errs

if __name__=='__main__':
    print(json.dumps(dict(kind='MOMENT_CHECK',abs_errors=tiny_moment())),flush=True);main()
