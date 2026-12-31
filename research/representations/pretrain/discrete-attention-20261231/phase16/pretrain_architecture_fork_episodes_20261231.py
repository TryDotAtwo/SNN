"""RFE1 proper raw byte LM: learned reset state, or uncertainty shared across real episodes.
A group bit chooses reset native start after observing its learned synchronizing raw action.
Training uses all tied occurrences and exact structural factorization, floating point log-likelihood.
"""
import numpy as np, math
def logmix(q,t):
    if t==0:return np.zeros_like(q)
    if t==255:return q
    return np.logaddexp(math.log1p(-t/255),math.log(t/255)+q)
def events(F,E0,raw,page=4096):
    F=np.asarray(F,dtype=int);E=1+256*np.asarray(E0,dtype=int);m=len(E);assert (E.sum(axis=1)==65536).all()
    reset={x:int(row[0]) for x,row in enumerate(F) if (row==row[0]).all()}
    gseq=[];pages=[];qs=[];base_nll=0.;sg=[];pg=[];sf=[];N=len(raw)
    # Full score at native root c=F_x(*); each event independent of all altered earlier starts.
    for j in range(0,N,page):
        k=0;start=0;g=None;oldstate=0;episode_scores=np.zeros(m);S=None
        for x in raw[j:j+page]:
            base_nll-=math.log(E[oldstate,x]/65536)
            oldstate=F[x,oldstate]
            if g is not None and S is not None:
                z=np.log(E[S,x]);episode_scores+=z-z[start]
                S=F[x,S]
                if (S==S[0]).all():S=None
            if x in reset:
                if g is not None:
                    gseq.append(g);pages.append(j//page);qs.append(episode_scores)
                g=x;start=reset[x];episode_scores=np.zeros(m);S=np.arange(m)
        if g is not None:
            gseq.append(g);pages.append(j//page);qs.append(episode_scores)
    return np.asarray(gseq,dtype=int),np.asarray(pages,dtype=int),np.stack(qs) if qs else np.zeros((0,m)),reset,base_nll
def best_rate(q):
    # Each column s separately; derivatives of real λ log mixtures are decreasing.
    # Compare the actual two neighboring discrete byte tickets; saturation-stable interior derivative.
    if not len(q):return 0,0.
    lo=0;hi=255
    while hi-lo>1:
        t=(lo+hi)//2;a=t/255
        z=1/(1+np.exp(np.clip(math.log1p(-a)-math.log(a)-q,-700,700)))
        if float(np.sum(z-a))>=0:lo=t
        else:hi=t
    a=sum(logmix(q,lo));b=sum(logmix(q,hi))
    return (lo,float(a)) if a>=b else (hi,float(b))
def pack(rows,key):
    if not rows:return b''
    # Uniform compact group support count; no zero means OFF-only, support 256 uses 2 bytes.
    out=bytearray(b'RFE1'+bytes([key])+len(rows).to_bytes(2,'big'))
    for g,(mode,s,t) in sorted(rows.items()):
        out.extend((g,mode,s))
        if mode:out.append(t)
    return bytes(out)
def fit(F,E0,raw,page=4096):
    gs,ps,qs,reset,nll=events(F,E0,raw,page);ans={};ln2=math.log(2)
    for key in [0,1]:
        gg=gs if key==0 else np.array([reset[int(g)] for g in gs],dtype=int)
        opts={}
        for g in sorted(set(gg)):
            ids=gg==g;q=qs[ids];p=ps[ids];c=reset[int(gs[np.flatnonzero(ids)[0]])]
            totals=np.zeros((int(p.max())+1,len(E0)))
            np.add.at(totals,p,q) # Absent pages sum to 0; log mixing contributes zero there.
            r={0:(0.,(0,c,255))};v=q.sum(axis=0);s=int(v.argmax())
            r[1]=(float(v[s])-3*8*ln2,(0,s,255))
            for name,z in [(2,q),(3,totals)]:
                best=(-math.inf,None)
                for s in range(len(E0)):
                    if s==c:continue
                    t,a=best_rate(z[:,s]);
                    if t==0 or t==255:continue # Endpoints represented by OFF/fixed more cheaply.
                    if a-4*8*ln2>best[0]:best=(a-4*8*ln2,(name-1,s,t))
                r[name]=best
            opts[int(g)]=r
        for label,allowed in [('fixed',(0,1)),('fresh',(0,1,2)),('shared',(0,1,3)),('joint',(0,1,2,3))]:
            rows={};gain=0.
            for g,r in opts.items():
                winner=max(allowed,key=lambda j:r[j][0])
                if winner and r[winner][0]>0:rows[g]=r[winner][1];gain+=r[winner][0]
            cp=pack(rows,key)
            if cp:gain-=7*8*ln2
            if gain<=0:rows={};gain=0.;cp=b''
            if label not in ans or gain>ans[label][0]:ans[label]=(gain,cp,rows,key)
    return ans,dict(bytes=len(raw),episodes=len(gs),reset_symbols=len(reset),default_nll=nll)
def score(F,E0,raw,cp,page=4096,force_fresh=False):
    gs,ps,qs,reset,nll=events(F,E0,raw,page);key,rows=unpack(cp)
    gg=gs if key==0 else np.array([reset[int(g)] for g in gs],dtype=int)
    gain=0.;breakdown={};counts={}
    for g,(mode,s,t) in rows.items():
        ids=gg==g;q=qs[ids,s];p=ps[ids];counts[g]=len(q)
        if mode==0:z=float(q.sum())
        elif mode==1 or force_fresh:z=float(logmix(q,t).sum())
        else:z=float(logmix(np.bincount(p,weights=q,minlength=(len(raw)+page-1)//page),t).sum())
        gain+=z;breakdown[g]=z
    return dict(nats=nll-gain,bpb=(nll-gain)/(len(raw)*math.log(2)),gain_vs_native=gain,group_gains=breakdown,group_episodes=counts)
def unpack(cp):
    if not cp:return 0,{}
    if cp[:4]!=b'RFE1':raise ValueError('format')
    k=cp[4];n=int.from_bytes(cp[5:7],'big');t=7;rows={}
    for _ in range(n):
        g,m,s=cp[t:t+3];t+=3
        if m:q=cp[t];t+=1
        else:q=255
        if m not in (0,1,2) or g in rows:raise ValueError('row')
        rows[g]=(m,s,q)
    if t!=len(cp) or k not in (0,1):raise ValueError('trailing/invalid')
    return k,rows
