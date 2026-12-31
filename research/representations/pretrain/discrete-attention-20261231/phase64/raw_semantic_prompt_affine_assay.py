"""Prospective fresh prompt multi-head affine cylinder assay.
One immutable actual raw prefix/source trie per case; exact guard and
first-head generic fallback, no heldout model changes. Aggregate bank mass."""
from semantic_prompt_affine import Heads,response,modes
from semantic_prompt_packet import Refused
from fractions import Fraction as F
from collections import defaultdict,Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from big_factor_log_intervals import mantissa_bounds
import subprocess,json
Q=1<<32
def logb(x):
    # Exact directed log2 of a positive rational endpoint, same 32-bit
    # tick resolution used elsewhere in the actual experiment.
    n,d=x.numerator,x.denominator
    a,b=mantissa_bounds(n,32);c,e=mantissa_bounds(d,32);return F(a-e,Q),F(b-c,Q)
def qround(x,up=False):
    a=x.numerator*Q;b=x.denominator;return -(-a//b)if up else a//b
def exact_native(v):
    lo=F(v['lo_m'])*F(2)**v['lo_e'];hi=F(v['hi_m'])*F(2)**v['hi_e'];return lo,hi
def evaluate(target,M,B,F0):
    t=perf_counter();end=t+F0['prompt_seconds'];names=F0['prompt_models'];W=[Path(F0['models'][k]['path']).read_bytes()for k in names];H=Heads(W);assert H.C.T.prefix_free
    # First selected model uses shared exposure and exact generic fallback.
    A=[];I=[];headrows=[];prep=Counter()
    for j,(o,p,y,L)in enumerate(target):
        if perf_counter()>=end:break
        try:
            case=H.C.compile(p,end);qs=None
            if not case.pre and not any(k!=0 for k,q in case.branch):
                Z=[z for z in H.C.root_Z if z[0]==len(p)];qs=[]
                for m in H.M:
                    V=m.laws(Z)if Z else []
                    q=tuple(sum(r[i]for r in V)/len(V)for i in range(len(m.A)))if V else None
                    qs.append((m.gate,q))
            A.append(case);I.append(j);headrows.append(qs);prep['affine_guard']+=qs is not None;prep['generic_guard']+=qs is None;prep['branch_parser_calls']+=case.stats['branch_parser_calls']
        except RuntimeError:prep['context_refusal']+=1
    compile_sec=perf_counter()-t;stats=defaultdict(lambda:defaultdict(Counter));loss=defaultdict(lambda:[F(0),F(0)]);mass=defaultdict(lambda:[0,0,0,0,0,0,0,0]);N=0;native_final=None;rc=None
    for o,p,y,L in target:
        for g in ('all','depth_'+str(L)):
            for k in ['base']+names:stats[g][k]['requested']+=1
    def take(z,i,arm,lo,hi,winners=None,exact=False):
        nonlocal stats
        j=I[i];_,p,y,L=target[j];A0=H.M[0].A;gold=A0.index(y)if y in A0 else -1
        if winners is None:
            m=max(lo);winners=[k for k,v in enumerate(hi)if v>=m]
        resolved=exact or len(winners)==1;correct=resolved and bool(winners)and min(winners)==gold
        for g in ('all','depth_'+str(L)):
            c=stats[g][arm];c['evaluated']+=1;c['oov']+=gold<0;c['resolved']+=resolved;c['exact_tie']+=exact and len(winners)>1
            if gold>=0:
                c['correct_lower']+=correct;c['correct_upper']+=correct if resolved else gold in winners
                if lo[gold]>0:
                    a,b=logb(lo[gold]);d,e=logb(hi[gold]);loss[g,arm][0]-=e;loss[g,arm][1]-=a;c['known_gold_nll_rows']+=1
            z0,z1=sum(lo),sum(hi);p0,p1=(lo[gold],hi[gold])if gold>=0 else(F(0),F(0));m=mass[g,arm]
            assert z0<=1+F(1,Q) and z1>=0
            m[0]+=qround(z0);m[1]+=qround(z1,True);m[2]+=qround(p0);m[3]+=qround(p1,True)
            if gold>=0 and z0>0:
                u=p0/(p0+z1-hi[gold]);v=p1/(p1+z0-lo[gold]);m[4]+=qround(u);m[5]+=qround(v,True);c['conditional_known_rows']+=1
            if p0>0:
                m[6]+=qround(1/p1);m[7]+=qround(1/p0,True);c['positive_correct_cylinder_rows']+=1
    if A and perf_counter()<end:
      with TemporaryDirectory()as tmp:
        path=Path(tmp)/'prompt.spa';path.write_bytes(H.C.packet(A));remain=end-perf_counter();cap=sum(len(c.prompt)+len(H.C.T.child)-1 for c in A)
        proc=subprocess.Popen([F0['prompt_affine_executable'],str(path),str(F0['prompt_named_budget']),'1',str(cap),str(max(.001,remain)),str(len(names))],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        for line in proc.stdout:
            z=json.loads(line)
            if 'case' not in z:native_final=z;continue
            i=z['case'];N+=1;B0=[exact_native(r['base'])for r in z['scores']];take(z,i,'base',[x[0]for x in B0],[x[1]for x in B0],z['base_best'],bool(z['exact']))
            if not z.get('affine') or headrows[i] is None:
                x=[exact_native(r['semantic'])for r in z['scores']];take(z,i,names[0],[v[0]for v in x],[v[1]for v in x],z['semantic_best'],bool(z['exact']));continue
            E=z['exposures']
            for k,(gate,q)in zip(names,headrows[i]):
                L=response(E,q,gate,'lo');U=response(E,q,gate,'hi');lo=[x[1]for x in L];hi=[x[1]for x in U];win=modes(L,U,1);ex=False
                if k==names[0]:
                    for j,r in enumerate(z['scores']):
                        a,b=exact_native(r['semantic']);assert max(a,lo[j])<=min(b,hi[j])
                    win=z['semantic_best'];ex=bool(z['exact'])
                elif len(win)>1 and z.get('exact_exposures'):
                    X=response(z['exact_exposures'],q,gate)
                    if all(X[j]is not None for j in win):
                        b=max(X[j][1]for j in win);win=[j for j in win if X[j][1]==b];ex=True
                take(z,i,k,lo,hi,win,ex)
        err=proc.stderr.read();rc=proc.wait()
    O={}
    for g,D in stats.items():
      O[g]={}
      for k,c in D.items():
        c['uncompleted']=c['requested']-c['evaluated'];c['correct_upper_requested']=c['correct_upper']+c['uncompleted'];v=loss[g,k];m=mass[g,k];n=max(1,c['evaluated']);nn=max(1,c['conditional_known_rows']);a=max(1,c['positive_correct_cylinder_rows'])
        O[g][k]=dict(c,known_gold_NLL_display=list(map(float,v)),known_gold_NLL=list(map(str,v)),mean_valid_bank_mass=[float(F(m[0],Q*n)),float(F(m[1],Q*n))],mean_unconditional_correct_cylinder=[float(F(m[2],Q*n)),float(F(m[3],Q*n))],mean_correct_given_bank=[float(F(m[4],Q*nn)),float(F(m[5],Q*nn))],mean_iid_attempts_given_positive_correct_cylinder=[float(F(m[6],Q*a)),float(F(m[7],Q*a))])
    return dict(scope='fresh BOS prefix-free frozen bank; true raw cylinders, affine guard shared all head source exposure, first-head exact generic fallback, other guards unknown',models=names,aggregate=O,compiled=len(A),evaluated=N,compile_seconds=compile_sec,prep=dict(prep),native_final=native_final,exit_code=rc,seconds=perf_counter()-t)
