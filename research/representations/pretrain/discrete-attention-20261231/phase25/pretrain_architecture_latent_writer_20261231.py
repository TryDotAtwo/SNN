"""FIT-only structural sensitivity of explicit source-attribution memory on frozen JCG1, standard library core. No optimization."""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import sys,time,math,hashlib,json,resource
def zero(n):return [F(0)]*n
def shape(g,priors,nums,order):
    N=len(nums);defs,m=g;pt=sorted({0,N}|set(defs)|{q for p,q,c,j,cens in m});ix={p:i for i,p in enumerate(pt)};out=[[] for p in pt]
    # j=0 is BASE/empty. Real provider labels mapped separately.
    enc={j:i+1 for i,j in enumerate(order)};h=len(enc)+1;P=[]
    for i,p in enumerate(pt[:-1]):
        a=zero(h);a[0]=defs.get(p,F(1))
        for j,z in priors.get(p,{}).items():a[enc[j]]=z
        assert sum(a)==1
        P.append(a);out[i].append((i+1,0,False,a[0]))
    for p,q,z,j,cens in m:
        out[ix[p]].append((ix[q],enc[j],not cens,z*F(1<<(64*(q-p)),math.prod(nums[p:q]))))
    return P,out
def analyze(P,E):
    """E[i] edges (destination, proposal id incl BASE0, complete-native-write bool, positive relative matched evidence)."""
    n=len(E);h=len(P[0]);B=zero(n);B[-1]=F(1)
    for i in range(n-2,-1,-1):B[i]=sum((w*B[k] for k,j,wr,w in E[i]),F(0))
    # A contains true NULL forward mass at boundaries and provenance decomposition, prior to y[i]. Positive vanilla base available.
    A=[zero(h) for _ in E];A[0][0]=F(1)
    for i,edges in enumerate(E):
        a=A[i];z=sum(a)
        for k,j,wr,w in edges:
            if wr:A[k][j]+=w*z
            else:
                for l,al in enumerate(a):
                    if al:A[k][l]+=w*al
    Z=B[0];assert Z==sum(A[-1]);states=[zero(h) for _ in E];states[0][0]=F(1);freeze=zero(n);cheap=zero(n);freeze[0]=cheap[0]=F(1);expos=zero(h);expos[0]=F(1)
    arm=[[[0.,0.,0.]for _ in range(h)]for _ in E];arm[0][0][0]=1.;farm=[[0.,0.,0.] for _ in E];farm[0][0]=1.
    maxread=[-1]*n;maxread[0]=0;rd=[[0.,0.,0.]for _ in E];rd[0][0]=1.;active_vertices=0;ambiguous_vertices=0;any_mass=0.
    for i,row in enumerate(E[:-1]):
        p=P[i];a=A[i];s=sum(a);assert s>0;mu=[al/s for al in a];avg0=sum((mu[l]*p[l] for l in range(1,h)),F(0));avgr=sum((expos[l]*p[l] for l in range(1,h)),F(0))
        elig=bool(avg0);active_vertices+=elig;ambiguous_vertices+=elig and sum(bool(x) for x in a)>1;any_mass+=float(s*B[i]/Z)*elig
        for k,j,wr,w in row:
            t=[F(0)]+[F(l==j)-p[l] for l in range(1,h)];tm=(mu[j] if j else 0)-avg0;te=(expos[j] if j else 0)-avgr
            for l,al in enumerate(states[i]):
                if al:states[k][j if wr else l]+=w*al*(1+t[l])
            freeze[k]+=freeze[i]*w*(1+tm);cheap[k]+=cheap[i]*w*(1+te)
            # Reduced posterior path transition only for finite-T diagnostics, never used by inference.
            q=float(w*B[k]/B[i]);v=farm[i];d=farm[k];u=float(tm)
            d[0]+=q*v[0];d[1]+=q*(v[1]+v[0]*u);d[2]+=q*(v[2]+v[1]*u)
            isread=int(any(t[l] and a[l] for l in range(h)));maxread[k]=max(maxread[k],maxread[i]+isread)
            for count,m in enumerate(rd[i]):rd[k][min(2,count+isread)]+=m*q
            for l,v in enumerate(arm[i]):
                u=float(t[l]);d=arm[k][j if wr else l];d[0]+=q*v[0];d[1]+=q*(v[1]+v[0]*u);d[2]+=q*(v[2]+v[1]*u)
        # Causal low-cost comparator, updated *after* the current raw start, even if actual atom doesn't match.
        expos=[p[0]*x+(p[l] if l else 0) for l,x in enumerate(expos)]
    dyn,fr,ch=sum(states[-1])/Z,freeze[-1]/Z,cheap[-1]/Z
    if maxread[-1]<=1:assert dyn==fr
    sv=[sum(v[j] for v in arm[-1])for j in range(3)];fv=farm[-1]
    assert abs(sv[0]-1)<1e-11 and abs(fv[0]-1)<1e-11 and abs(sv[1]-fv[1])<1e-10 and abs(sum(rd[-1])-1)<1e-11
    def ln(r):return math.log(float(r))
    return dict(dyn_nats=ln(dyn),fr_nats=ln(fr),cheap_nats=ln(ch),dyn_fr_nats=ln(dyn/fr),sign=(dyn>fr)-(dyn<fr),gradient_dyn=sv[1],gradient_fr=fv[1],H_dyn=2*sv[2]-sv[1]**2,H_fr=2*fv[2]-fv[1]**2,p_two=rd[-1][2],maxread=maxread[-1],active=active_vertices,ambig=ambiguous_vertices,expected_active=any_mass,fr_bits=max(fr.numerator.bit_length(),fr.denominator.bit_length()),dyn_bits=max(dyn.numerator.bit_length(),dyn.denominator.bit_length()),maxfilter=max(sum(bool(x) for x in a) for a in A))
def run(tmp,root):
    import joint_native as J
    D=J.load_train(tmp);assert len(D)==513 and sum(map(len,D))==262025 and J.docsha(D)=='4f0656519bb9da66ab547774487e11b324b78b5a2edeae5043f1596a74093896'
    cp=(tmp/'joint.bin').read_bytes();b,p=J.unpack(cp);assert len(cp)==9330 and len(p)==1928;st=time.perf_counter();B=J.Base(b)
    class Capt(J.Offers):
        def exact_starts(self,prefix):
            r,a=super().exact_starts(prefix)
            if a:self.weights[len(prefix)]={j:w for j,w,_,_ in a}
            return r,a
    O=Capt(p,root);t_setup=time.perf_counter()-st;prep=score=0.;tot=Counter();records=Counter();signs=Counter();mx=Counter();hist=Counter()
    for d in D:
        t=time.perf_counter();O.weights={};g,f=O.graph(d);nums=B.raw(d);P,E=shape(g,O.weights,nums,O.M.order);prep+=time.perf_counter()-t;t=time.perf_counter();x=analyze(P,E);score+=time.perf_counter()-t
        records.update(f);signs[str(x['sign'])]+=1;hist['multi' if x['maxread']>=2 else 'one' if x['maxread']==1 else 'zero']+=1
        for k,v in x.items():
            if k in ('maxread','fr_bits','dyn_bits','maxfilter'):mx[k]=max(mx[k],v)
            elif k!='sign':tot[k]+=v
        mx['first_derivative_abs_gap']=max(mx['first_derivative_abs_gap'],abs(x['gradient_dyn']-x['gradient_fr']))
    assert records['start_sites']==2284 and records['offered']==3866 and records['matching_edges']==2714
    return dict(docs=len(D),raw_bytes=sum(map(len,D)),sha=J.docsha(D),cp_sha256=hashlib.sha256(cp).hexdigest(),provider_ids=O.M.order,engineering=dict(setup_s=t_setup,graph_base_s=prep,score_s=score,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sites=records,totals=tot,maxima=mx,sign_dyn_vs_fr=signs,read_path_scope=hist,evidence='Frozen previous FIT only. Exact rational source/finite-theta relative laws. Diagnostic real Taylor coefficients use float posterior transitions. No score-directed changes.')
if __name__=='__main__':
    tmp=Path(sys.argv[1]);sys.path.insert(0,str(tmp));print(json.dumps(run(tmp,Path(sys.argv[2])),sort_keys=True),flush=True)
