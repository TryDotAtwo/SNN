"""Reproduce frozen decTest native terminal acquisition from pinned TRAIN only.
No reserve/root evaluator parser, no known arithmetic. Output manifest.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
import hashlib,math,json,sys,time
import pretrain_native_dectest_screen_20261231 as S
import pretrain_native_dectest_terminal_20261231 as M
import pretrain_native_dectest_controls_20261231 as Z
import pretrain_native_dectest_terminal_deploy_20261231 as DP
from gsm_arithmetic_deploy import packbase

def factors(L,wire):
    if not wire:return [F(1)]*L.n
    A=DP.Terminal.load(wire);out=[]
    for e,x in zip(L.event,L.args):
        m=A.mode(x,e.context)
        if m is None:out.append(F(1));continue
        y,g=m;g=F(g,256);out.append(1-g+g*(e.ratio if M.match(e,y) else 0))
    return out
def exactcmp(a,b,price):
    c=Counter(x/y for x,y in zip(a,b) if x!=y);n=math.prod(r.numerator**k for r,k in c.items());d=math.prod(r.denominator**k for r,k in c.items());bits=price*8
    return (n>d<<bits if bits>=0 else n<<(-bits)>d),dict(bits=bits,num_bits=n.bit_length(),den_bits=d.bit_length(),log_net=math.log(n)-math.log(d)-bits*M.LN2)

def run(role_budget=4,local_seconds=60):
    start=time.perf_counter();D=S.read()
    # Input-only boundary occurrence selection, no output labels.
    Q=defaultdict(set)
    for k,e in S.trace(D):Q[k[0]].add((e[0],e[1]))
    bound=min(Q,key=lambda x:(-len(Q[x]),x))
    B=M.basefit(D,4);E,G,info=M.dataset(D,bound,B);GR,rd=M.role_groups(D,E,bound)
    _,rr=M.screen(D,E,GR);ordered=[]
    for q in rr['leading']:
        if q['best']['K']>1 and q['improvement']>0:
            k=(bytes.fromhex(q['key'][0]),bytes.fromhex(q['key'][1]),*q['key'][2:])
            Y={E[i].target for i,a in GR[k] if E[i].kind=='whole'}
            ordered.append((sum(len(M.field(v)) for v in Y),-q['improvement'],k,q))
    ordered.sort(key=lambda z:(z[0],z[1],z[2]))
    bw=packbase(B,4);EB=DP.Base(bw);bsha=hashlib.sha256(bw).hexdigest();manifest=[]
    for _,__,k,q in ordered[:role_budget]:
        L=M.Local(k,GR[k],E);z,b,_=L.presplits(0);z,ori=M.orientation_birth(L,z);z,fit=M.improve(L,z,local_seconds);ctr=Z.controls(L,z['o'])
        A=DP.Terminal.load(z['wire']);sc=factors(L,z['wire']);assert sc==L.score(z)
        arms={'off':b'','constant':b['wire'],**{key:v['wire'] for key,v in ctr.items()}};proof={}
        for key,w in arms.items():
            yes,c=exactcmp(sc,factors(L,w),len(z['wire'])-len(w));proof[key]=dict(positive=yes,**c)
        by=defaultdict(list)
        for a,e in zip(L.args,L.event):by[e.doc].append((e.start,a))
        for di,d in enumerate(D):assert [(p,x) for p,x,m in A.sites(d,True)]==by[di]
        actual=defaultdict(lambda:F(1))
        for e,r in zip(L.event,sc):actual[e.doc]*=r
        for di in by:
            if by[di]:assert A.evidence(D[di],EB)==actual[di]
        x0=next(i for i,s in enumerate(z['states']) if z['modes'][s] is not None)
        args=L.args[x0];mode=z['modes'][z['states'][x0]]
        p=b'x '+L.key[1]+b' '+b' '.join(args)+b' '+L.key[0]+bytes([L.key[3]])
        assert A.sites(p)[-1][2]==mode;A.next_law(p,EB);A.next_law(p+b' '+mode[0][:1],EB)
        hits=sum(m is not None and M.match(e,m[0]) for e,x in zip(L.event,L.args) for m in [A.mode(x,e.context)])
        active=sum(A.mode(x,e.context) is not None for e,x in zip(L.event,L.args))
        manifest.append(dict(key=[k[0].hex(),k[1].hex(),*k[2:]],model=M.printable(z),native_hex=z['wire'].hex(),
            constant=M.printable(b),arms_hex={key:w.hex() for key,w in arms.items()},controls={key:Z.summary(v) for key,v in ctr.items()},
            exact_priced_native_over_arms=proof,accepted=all(v['positive'] for v in proof.values()),events=L.n,active=active,native_mode_hits=hits,
            distinct_inputs=len(set(L.args)),raw_full_replay=True,all_source_sites=True,next_law_checks=2,fit=fit,orientation=ori))
    return dict(train_digest=S.DIGEST,base_bytes=len(bw),base_sha=bsha,base_order=4,role=rd,models=manifest,wall_s=time.perf_counter()-start)
if __name__=='__main__':print(json.dumps(run(),indent=2))
