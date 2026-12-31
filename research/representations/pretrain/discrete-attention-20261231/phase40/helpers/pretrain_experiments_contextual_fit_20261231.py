"""One authorized bounded old FIT answer-only experiment. No reserve.
VDC1 proper learned class code, matched literal/ordinal/context copy vs supplied arithmetic roles."""
import sys,time,math,json,hashlib,resource,collections,heapq,struct
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from valid_code import Code,decimal,fitrow,tickets,rowwire,uv,field,priority,STOP
from qonly_answer_deploy import target,parse,unique_values,features,fwire,module,unpack_module,output,render,Cursor
from qonly_bank_fit import docs,feature_bank,MOD_CAP,logF,sha,emit,indices
from qonly_answer_fit import compile_pool,proposals,Arm,attempt,compare_ratios
from gsm_raw_arithmetic import LEX,OPS,apply
from gsm_question_route import token
from preflight import qcmp
from likelihood_profile import factors
HERE=Path(__file__).parent
ORIGINAL_TOTAL=321.9534518579999;CRASH_CHARGE=12.0;TOTAL=ORIGINAL_TOTAL-CRASH_CHARGE;FREE=90.0
OPIDS=(-1,0,1,3,4)
def nll(P):return -math.fsum(logF(x)for x in P)
def nats(x):return math.log(x.numerator)-math.log(x.denominator)
def qtags(fs):return frozenset([b'',*(fwire(f)for f in fs)])
def rootrow(c,b):
    # Fast exact optimum candidate with verified exchange inequalities.
    m=len(c);D=1<<b;k=[1]*m;heap=[(-a*math.log1p(1),1,i)for i,a in enumerate(c)];heapq.heapify(heap)
    for _ in range(D-m):
        _,_,i=heapq.heappop(heap);k[i]+=1
        heapq.heappush(heap,(-c[i]*math.log1p(1/k[i]),k[i],i))
    # Every selected last increment dominates every next increment.
    for i in range(m):
        if k[i]<=1:continue
        for j in range(m):
            if not c[j]:continue
            z=collections.Counter()
            factors(z,F(k[i],k[i]-1),c[i]);factors(z,F(k[j],k[j]+1),c[j])
            if qcmp(z)<0:return tickets(c,b)
    return tuple(k)
def optrow(c):
    m=len(c);best=None
    for b in range((m-1).bit_length(),9):
        k=rootrow(c,b);fee=len(rowwire(b,k))
        if best is None:best=(b,k,fee);continue
        a,h,cost=best;z=collections.Counter()
        for n,x,y in zip(c,k,h):
            if n:factors(z,F(x,y)*(F(2)**(a-b)),n)
        z[2]-=8*(fee-cost)
        if qcmp(z)>0:best=(b,k,fee)
    return best[:2]
def rowchange(c,old,new,fee):
    a,h=old;b,k=new;z=collections.Counter()
    for n,x,y in zip(c,k,h):
        if n:factors(z,F(x,y)*(F(2)**(a-b)),n)
    z[2]-=8*fee;return qcmp(z)
def rowlen(k,V):d,s,f=k;return len(uv(d))+len(field(s))+len(field(f))+len(rowwire(*V))
def mle_gain(c,old):
    b,k=old;N=sum(c);return sum(x*math.log(x*(1<<b)/(N*t))for x,t in zip(c,k)if x)if N else 0.0

def basefit(Q,Y,F0,rowF,deadline):
    st=time.perf_counter();D=decimal();M=collections.defaultdict(int);L=collections.defaultdict(int);docE=[];E=[];rootmask=collections.defaultdict(int)
    for i,s in enumerate(Y):
        assert D.valid(s);d=D.start;h=b'';V=0
        for x in (*s,STOP):
            n=len(E);bit=1<<n;E.append((i,d,h,x));V|=bit;rootmask[d]|=bit;L[d,x]|=bit
            for k in range(1,len(h)+1):M[d,h[-k:]]|=bit
            if x!=STOP:d=D.rows[d][x];h+=bytes([x])
        docE.append(V)
    def counts(d,mask):return [(mask&L[d,x]).bit_count()for x in D.labels(d)]
    rows={(d,b'',b''):optrow(counts(d,rootmask[d]))for d in range(len(D.rows))}
    base=Code(D,rows);wirelen=len(base.wire());initial=wirelen;initial_nll=nll([base.p(q,s)for q,s in zip(Q,Y)])
    accepted=[];cnt=collections.Counter();covered=collections.defaultdict(int);own={}
    def birth(k,old,mask):
        nonlocal wirelen
        d,s,f=k;c=counts(d,mask)
        if not sum(c):return False
        # Heuristic MLE admission; use actual minimum key/row bytes.
        bmin=(len(c)-1).bit_length();fee0=rowlen(k,(bmin,tuple([1]*(len(c)-1)+[(1<<bmin)-len(c)+1])))+len(uv(len(rows)+1))-len(uv(len(rows)))
        if mle_gain(c,old)<=8*fee0*math.log(2):cnt['mle_not_admitted']+=1;return False
        v=optrow(c);fee=rowlen(k,v)+len(uv(len(rows)+1))-len(uv(len(rows)))
        if wirelen+fee>MOD_CAP:return False
        cnt['exact_candidates']+=1
        if rowchange(c,old,v,fee)<=0:return False
        rows[k]=v;wirelen+=fee;accepted.append((len(s),bool(f),fee,sum(c)));return True
    for d,s in sorted(M,key=lambda k:(-len(k[1]),k)):
        if time.perf_counter()>=deadline:return None,dict(status='suffix stage timeout',processed=cnt['suffix'],menu=len(M),wall=time.perf_counter()-st)
        cnt['suffix']+=1;mask=M[d,s]&~covered[d];k=d,s,b''
        if birth(k,rows[d,b'',b''],mask):own[k]=mask;covered[d]|=mask;cnt['suffix_accepted']+=1
    for d in rootmask:own[d,b'',b'']=rootmask[d]&~covered[d]
    # Complete Q feature activation per disjoint selected base-key event block. 
    Fbytes=[fwire(f)for f in F0]
    for k,A in sorted(own.items()):
        if time.perf_counter()>=deadline:return None,dict(status='Q-feature stage timeout',processed=dict(cnt),wall=time.perf_counter()-st)
        d,s,_=k;G=collections.defaultdict(int);bydoc=collections.defaultdict(int)
        for j in indices(A):bydoc[E[j][0]]|=1<<j
        for i,m in bydoc.items():
            for f in rowF[i]:G[f]|=m
        cov=0;cnt['feature_menu']+=len(G)
        for f,m in sorted(G.items(),key=lambda z:(len(Fbytes[z[0]]),Fbytes[z[0]]),reverse=True):
            if time.perf_counter()>=deadline:return None,dict(status='Q-feature stage timeout',processed=dict(cnt),wall=time.perf_counter()-st)
            cnt['feature']+=1;mask=m&~cov
            if birth((d,s,Fbytes[f]),rows[k],mask):cov|=mask;cnt['feature_accepted']+=1
    B=Code(D,rows);raw=B.wire();assert len(raw)==wirelen and Code.load(raw).wire()==raw
    P=[B.p(q,s)for q,s in zip(Q,Y)]
    initial_model=base
    sign=compare_ratios([p/initial_model.p(q,y)for p,q,y in zip(P,Q,Y)],8*(len(raw)-initial))
    assert sign==0 if not accepted else sign>0
    return (B,P),dict(status='complete',initial_bytes=initial,initial_nll=initial_nll,bytes=len(raw),sha=sha(raw),nll=nll(P),rows=len(rows),accepted=len(accepted),offer_suffix=len(M),counts=dict(cnt),exact_paid_sign=sign,wall=time.perf_counter()-st)
def role_operands(q):
    M=list(LEX.finditer(q));O=[]
    for i,m in enumerate(M):
        a=token(q[:m.start()]);b=token(q[m.end():]);R={b'i'+uv(i),b'j'+uv(len(M)-1-i)}
        if a:R.add(b'l'+a[-1])
        if b:R.add(b'r'+b[0])
        O.append((F(m.group().decode()),frozenset(R)))
    return O
def result(op,a,b=None):return render(a if op==-1 else apply(OPS[op],a,b))
def rolewire(R):
    # Fixed opcode+gate, role selector literal feature+signed 4-bit represented in byte.
    b=bytearray(b'RCP1'+uv(len(R)))
    for op,t,V in R:
        assert op in OPIDS and 1<=t<=255 and len(V)==(1 if op==-1 else 2)
        b+=bytes([OPIDS.index(op),t])
        for f,e in V:
            assert -7<=e<=7 and(bool(f)==bool(e));b+=field(f)+bytes([e+7])
    return bytes(b)
def roleload(b):
    r=Cursor(b);assert r.take(4)==b'RCP1';A=[]
    for _ in range(r.u()):
        op,t=r.take(2);op=OPIDS[op];V=[]
        for j in range(1 if op==-1 else 2):
            f=r.take(r.u());e=r.take(1)[0]-7;V.append((f,e))
        A.append((op,t,tuple(V)))
    assert r.i==len(b)and rolewire(A)==b;return A
def pack(B,L,R):
    a=B.wire();b=module(L);c=rolewire(R)
    return b'VRC1'+struct.pack('<III',len(a),len(b),len(c))+a+b+c
def unpack(b):
    assert b[:4]==b'VRC1';a,c,d=struct.unpack_from('<III',b,4);assert len(b)==16+a+c+d
    return Code.load(b[16:16+a]),unpack_module(b[16+a:16+a+c]),roleload(b[16+a+c:])
def weight(f,e,F0):
    return (1<<max(0,e)) if f and f in F0 else (1<<max(0,-e))
def atomlaw(O,op,V):
    if not O:return F(1),{}
    A=[[weight(f,e,F0)for _,F0 in O]for f,e in V]
    den=math.prod(map(sum,A));G=collections.defaultdict(int);I=0
    import itertools
    for I0 in itertools.product(range(len(O)),repeat=len(V)):
        y=result(op,*(O[j][0]for j in I0));w=math.prod(A[k][j]for k,j in enumerate(I0))
        if y is None:I+=w
        else:G[y]+=w
    return F(I,den),{y:F(v,den)for y,v in G.items()}
def components(q,L,R):
    A=parse(q);Q=unique_values(A);F0=features(q);z={};beta=F(1)
    for p,f,t in L:
        y=output(p,A,Q,{})if not f or f in F0 else None
        if y is None:continue
        g=F(t,256);beta*=1-g;z={y:a*(1-g)for y,a in z.items()};z[y]=z.get(y,F(0))+g
    O=role_operands(q)
    for op,t,V in R:
        b,D=atomlaw(O,op,V);g=F(t,256);a=1-g+g*b;beta*=a;z={y:p*a for y,p in z.items()}
        for y,p in D.items():z[y]=z.get(y,F(0))+g*p
    assert beta+sum(z.values(),F(0))==1;return beta,z

class RolePrep:
    def __init__(self,Q,Y,deadline):
        self.O=[role_operands(q)for q in Q];self.n=np.asarray([len(x)for x in self.O],dtype=np.int64);N=len(Q);m=max(self.n);self.m=int(m);self.mask=np.arange(m)[None,:]<self.n[:,None]
        M=collections.defaultdict(list)
        for i,A in enumerate(self.O):
            for j,(x,R)in enumerate(A):
                for f in R:M[f].append((i,j))
        self.F={}
        for f,z in M.items():
            a=np.asarray(z,dtype=np.int64);rows,starts=np.unique(a[:,0],return_index=True)
            if len(rows)>=2:self.F[f]=(a[:,0],a[:,1],rows,starts,np.diff(np.r_[starts,len(a)]))
        self.hit={};self.bad={};self.pairs=0
        for op in OPIDS:
            ar=1 if op==-1 else 2;H=np.zeros((N,m)if ar==1 else(N,m,m),dtype=np.bool_);I=np.zeros_like(H)
            for i,O in enumerate(self.O):
                if time.perf_counter()>=deadline:raise TimeoutError
                if ar==1:
                    for j,(x,_)in enumerate(O):
                        y=result(op,x);H[i,j]=y==Y[i];I[i,j]=y is None;self.pairs+=1
                else:
                    for j,(x,_)in enumerate(O):
                        for k,(z,_)in enumerate(O):
                            y=result(op,x,z);H[i,j,k]=y==Y[i];I[i,j,k]=y is None;self.pairs+=1
            self.hit[op]=H;self.bad[op]=I
        # Positive integer arithmetic bound for one exponent/role ≤7, actual max operand count.
        assert self.m*self.m*(1<<14)<(1<<53)
    def weights(self,V):
        f,e=V;W=self.mask.astype(np.int64)*(1<<max(0,-e))
        if f:
            r,p,*_=self.F[f];W[r,p]=1<<max(0,e)
        return W
    def stats(self,op,V,role):
        H=self.hit[op];I=self.bad[op]
        if op==-1:return H.astype(np.int64),I.astype(np.int64),np.ones(len(self.n),dtype=np.int64)
        W=self.weights(V[1-role]);W= W[:,None,:] if role==0 else W[:,:,None]
        axis=2 if role==0 else 1
        return (H*W).sum(axis=axis),(I*W).sum(axis=axis),W.sum(axis=(1,2))
    def exact(self,op,V):
        H=self.hit[op];I=self.bad[op];W=self.weights(V[0]);D=W.sum(axis=1)
        if op==-1:return (H*W).sum(axis=1),(I*W).sum(axis=1),D
        A=self.weights(V[1]);W=W[:,:,None]*A[:,None,:]
        return (H*W).sum(axis=(1,2)),(I*W).sum(axis=(1,2)),D*A.sum(axis=1)

def choose_gate(r,fee):
    # Strictly concave finite grid search via floating proposals; exact whole accepted score later.
    d=r-1
    def G(t):return float(np.log1p(t*d/256).sum())-8*fee*math.log(2)
    a=1;b=255
    while a<b:
        m=(a+b)//2
        if G(m+1)>G(m):a=m+1
        else:b=m
    return G(a),a
def ratio(H,I,D,b):
    return np.divide(H/b+I,D,out=np.ones(len(b)),where=D!=0)

def role_scan(P,op,V,role,Bp,oldrows,deadline):
    # Full feature × nibble grid, sparse basis exact integer counts and FP proposal screen.
    b=np.asarray([float(p)for p in Bp]);h,i,u=P.stats(op,V,role)
    H=h.sum(axis=1);I=i.sum(axis=1);D=u*P.n
    r=ratio(H,I,D,b);d=r-1;sumd=float(d.sum());N=len(r)
    best=None;done=0;calls=0;screen=0
    def fee(v):return len(rolewire(oldrows+[(op,1,tuple(v))]))-len(rolewire(oldrows))
    def evalit(f,e,r2,U=None):
        nonlocal best,calls,screen
        v=list(V);v[role]=(f,e);k=fee(v)
        # At fixed min ticket, upper by concavity tangent. If derivative ≤0, max at1.
        if U is not None and best is not None and max(U/256,U*255/256)-8*k*math.log(2)<=best[0]:
            screen+=1;return
        s,t=choose_gate(r2,k);calls+=1
        cand=(s,t,tuple(v))
        if best is None or s>best[0]:best=cand
    evalit(b'',0,r)
    for f,(q,j,R,a,c)in sorted(P.F.items()):
        if time.perf_counter()>=deadline:raise TimeoutError
        # Aggregated selected subset by affected input rows.
        h0=np.add.reduceat(h[q,j],a);i0=np.add.reduceat(i[q,j],a);d0=u[R]*c
        for e in range(-7,8):
            if not e:continue
            l=1<<max(0,-e);w=1<<max(0,e);m=w-l
            rnew=ratio(l*H[R]+m*h0,l*I[R]+m*i0,l*D[R]+m*d0,b[R])
            U=sumd+float((rnew-r[R]).sum());done+=1
            v=list(V);v[role]=(f,e);k=fee(v)
            if max(U/256,U*255/256)-8*k*math.log(2)<=best[0]:screen+=1;continue
            r2=r.copy();r2[R]=rnew;evalit(f,e,r2,U)
    return best,dict(features=len(P.F),proposals=done+1,gate_calls=calls,heuristic_screen=screen)

def role_fit(P,op,Bp,oldrows,basebytes,deadline):
    st=time.perf_counter();V=tuple((b'',0)for _ in range(1 if op==-1 else 2));stats=[]
    # First scan may pick a feature even if whole branch does not pay; second role sees it.
    for j in range(len(V)):
        best,z=role_scan(P,op,V,j,Bp,oldrows,deadline);stats.append(z);V=best[2]
    s,t,V=best;fee=len(rolewire(oldrows+[(op,t,V)]))-len(rolewire(oldrows))
    H,I,D=P.exact(op,V);Q=[]
    for h,i,d,b in zip(H,I,D,Bp):
        p=b if not d else (int(h)+int(i)*b)/int(d)
        Q.append((F(256-t,256)*b+F(t,256)*p))
    sign=compare_ratios([q/b for q,b in zip(Q,Bp)],8*fee)
    ok=sign>0 and basebytes+len(rolewire(oldrows+[(op,t,V)]))<=MOD_CAP
    return (oldrows+[(op,t,V)],Q)if ok else (oldrows,Bp),dict(op=op,proposals=stats,exact_sign=sign,accepted=ok,fee=fee,ticket=t,gross=nll(Bp)-nll(Q),paid=nll(Bp)-nll(Q)-8*fee*math.log(2),wall=time.perf_counter()-st)
def save(out):(HERE/'contextual_fit_result.json').write_text(json.dumps(out,indent=1,default=str))
def run():
    st=time.perf_counter();deadline=st+TOTAL;fit_end=deadline-FREE
    from qonly_support_fit import acquired
    oi,acq=acquired();assert oi==OPIDS[1:]
    D,meta=docs();Q0=[q for q,a in D];Y=[target(a)for q,a in D];assert len(D)==4844
    F0,M,rowF=feature_bank(D);Q=[qtags(F0[j]for j in R)for R in rowF]
    out=dict(scope='old4844 FIT answer-only, no diagnostic or generalization',acquired_ops=acq,membership=meta,classes=len(set(Y)),raw_features=len(F0),original_total_cap=ORIGINAL_TOTAL,logging_crash_charge=CRASH_CHARGE,total_cap=TOTAL,free_reserve=FREE,wire_cap=MOD_CAP)
    Z,R=basefit(Q,Y,F0,rowF,fit_end);out['base']=R;emit('BASE',**R);save(out)
    if Z is None:return
    B,Bp=Z;(HERE/'contextual_fit_common_vdc.bin').write_bytes(B.wire());L=[parse(q)for q in Q0];U=[unique_values(v)for v in L]
    K,R=compile_pool(Y,L,U,[],fit_end);out['control_matrix']=R;emit('CONTROL_MATRIX',**R)
    if R['done']!=len(D):save(out);return
    PL,R=proposals(K,Bp,F0,M,rowF,fit_end);out['control_menu']=R;emit('CONTROL_MENU',**R)
    if R['providers_done']!=R['total']:save(out);return
    A=Arm(Bp);k=0;ct=time.perf_counter();fixed=len(B.wire())+16+len(rolewire([]))
    for item in PL:
        if time.perf_counter()>=fit_end:break
        # Match complete checkpoint cap including actual common base.
        if fixed+A.wire>=MOD_CAP:break
        old=(A.p[:],len(A.rows),len(A.accept),len(A.ledger),A.wire,set(A.keys))
        ok=attempt(A,K,item,F0,M);k+=1
        if ok and fixed+A.wire>MOD_CAP:
            A.p=A.p[:];A.p=old[0];del A.rows[old[1]:];del A.accept[old[2]:];del A.ledger[old[3]:];A.wire=old[4];A.keys=old[5]
        elif ok:emit('CONTROL_ACCEPT',record=A.accept[-1])
    out['literal_copy']=dict(menu=len(PL),processed=k,accepted=len(A.rows),nll=nll(A.p),bytes=len(pack(B,A.rows,[])),wall=time.perf_counter()-ct)
    if k!=len(PL):out['status']='control full menu unresolved';save(out);return
    z=compare_ratios([p/b for p,b in zip(A.p,Bp)],8*(A.wire-len(module([]))));assert z==0 if not A.rows else z>0
    out['literal_copy'].update(exact_paid_sign=z,counts=dict(A.count))
    emit('CONTROL_DONE',**out['literal_copy'])
    try:P=RolePrep(Q0,Y,fit_end)
    except TimeoutError:out['status']='full role sources unresolved';save(out);return
    out['role_prep']=dict(features=len(P.F),max_operands=P.m,score_cells=P.pairs,array_bytes=sum(v.nbytes for v in (*P.hit.values(),*P.bad.values())),wall=time.perf_counter()-st)
    emit('ROLE_PREP',**out['role_prep'])
    # Cheap conservative forecast using one full role scan observed (not formal upper). 
    basebytes=len(pack(B,A.rows,[]))-len(rolewire([]));R=[];p=A.p;states={};out['role_fit']=[]
    try:
        for j,op in enumerate(OPIDS):
            if time.perf_counter()>=fit_end:raise TimeoutError
            if j==1:
                # Remaining eight scans, compare elapsed one-copy scan and available time.
                remaining=fit_end-time.perf_counter();spent=out['role_fit'][0]['wall']
                out['role_forecast']=dict(remaining=remaining,copy_scan_seconds=spent,minimum_extrapolated=8*spent)
                if 8*spent>remaining:raise TimeoutError
                states['control']=(R,p)
            (R,p),z=role_fit(P,op,p,R,basebytes,fit_end);out['role_fit'].append(z);emit('ROLE',**z)
        states['joint']=(R,p)
    except TimeoutError:
        out['status']='role menu incomplete, no partial fit quality claim';out['wall']=time.perf_counter()-st;save(out);return
    states['base']=([],Bp);out['train']={}
    for name,(R,p)in states.items():
        cp=pack(B,[] if name=='base'else A.rows,R);assert len(cp)<=MOD_CAP;assert pack(*unpack(cp))==cp
        (HERE/f'contextual_fit_{name}.bin').write_bytes(cp);out['train'][name]=dict(bytes=len(cp),sha=sha(cp),nll=nll(p),roles=len(R))
    out['status']='frozen complete fit; free evaluation pending';save(out);emit('FROZEN',train=out['train'])
    rec=collections.Counter();pair=collections.Counter();cache={};N=0
    models={name:unpack((HERE/f'contextual_fit_{name}.bin').read_bytes())for name in states}
    usedF={k[2]for k in B.rows}
    for i,q in enumerate(Q0):
        if time.perf_counter()>=deadline:break
        pred={};tags=qtags(features(q));assert tags&usedF==Q[i]&usedF;U0=tags&usedF
        if U0 not in cache:cache[U0]=B.mode(U0)[0]
        mode=cache[U0]
        for name,(B0,L0,R0)in models.items():
            beta,Z=components(q,L0,R0);K={mode}|set(Z)
            p=lambda y:beta*B0.p(tags,y)+Z.get(y,F(0))
            y=min(K,key=lambda y:(-p(y),y));pred[name]=y;rec[name]+=y==Y[i]
            assert p(Y[i])==states[name][1][i]
        pair['joint_gain']+=pred['joint']==Y[i]and pred['control']!=Y[i];pair['joint_loss']+=pred['joint']!=Y[i]and pred['control']==Y[i];pair['different']+=pred['joint']!=pred['control'];N+=1
    out['free']=dict(done=N,correct=dict(rec),paired=dict(pair),base_modes=len(cache))
    out['wall']=time.perf_counter()-st;out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out['status']='complete FIT only; no independent quality'if N==len(D)else'free evaluation unresolved; no partial quality claim';save(out);emit('FINAL',**out['free'],wall=out['wall'])
if __name__=='__main__':run()
