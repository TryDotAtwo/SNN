"""One CP-only constructed fresh prompt. No corpus access.
Prepare packet and independently verify native exact + directed outputs.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,sys,hashlib
from time import perf_counter
from semantic_prompt_packet import Compiler
from raw_semantic_context import ContextModel
from raw_semantic_deploy import base_params
from raw_semantic_launch import pack
PROMPT=b'[["x","y","R_0_+"],["y","z","R_1_+"]],["x","z",'
def model():
    C=ContextModel.read(Path('graphlog_rule13_semantic_context.bin').read_bytes())
    h=Path('graphlog_rule13_heads_weighted.bin').read_bytes();base=Path('graphlog_rule13_raw_ppm_copy.bin').read_bytes()
    return Compiler(pack(C,bytes.fromhex('225d5d'),'weighted',h,1,1,base))
def prep(path):
    M=model();C=M.compile(PROMPT);assert M.T.prefix_free and len(M.M.A)==20
    assert C.stats['full_offer_rows'] and C.branch and C.branch[0][0]==0
    p=M.packet([C]);Path(path).write_bytes(p)
    print(json.dumps(dict(packet_bytes=len(p),packet_sha=hashlib.sha256(p).hexdigest(),candidate_count=len(M.M.A),trie_nodes=len(M.T.child),**C.stats),sort_keys=True))
def ppm(raw,D,t):
    y=raw[t];p=F(1);E=set()
    for d in range(min(D,t),-1,-1):
        x=raw[t-d:t];R=Counter(raw[j]for j in range(d,t)if raw[j-d:j]==x and raw[j]not in E)
        if not R:continue
        n=sum(R.values());k=len(R)
        if y in R:return p*F(R[y],n+(0 if k==256-len(E)else k))
        assert k<256-len(E);p*=F(k,n+k);E.update(R)
    assert y not in E
    return p/F(256-len(E))
def direct(raw,C,rows,sem):
    D,cap,K,a,b=base_params(C.M.base);assert cap//12>2+3*(D+1)*len(raw)
    x=[ppm(raw,D,t)for t in range(len(raw))]
    A=[F(0)]*(len(raw)+1);A[0]=1;pending=F(0);s,tick=C.M.gate
    for i in range(len(raw)):
        tail=raw[i:];q=rows.get(i)if sem else None;g=F(tick,s+tick)if q else F(0)
        ordinary=A[i]*(1-g);copies=F(b,a+b)if i else F(0)
        A[i+1]+=ordinary*(1-copies)*x[i]
        if copies:
            n=sum(min(K,i-p)for p in range(i));w=ordinary*copies/n
            for p in range(i):
                for l in range(1,min(K,i-p)+1):
                    z=raw[p:p+l]
                    if len(z)<=len(tail)and tail.startswith(z):A[i+l]+=w
                    elif len(z)>len(tail)and z.startswith(tail):pending+=w
        if q:
            for z,v in zip(C.M.A,q):
                w=A[i]*g*v
                if len(z)<=len(tail)and tail.startswith(z):A[i+len(z)]+=w
                elif len(z)>len(tail)and z.startswith(tail):pending+=w
    return A[-1],A[-1]+pending
def v(x,side):
    m=x[side+'_m'];e=x[side+'_e'];return F(m<<e)if e>=0 else F(m,1<<-e)
def q(x):return F(int(x[0]),int(x[1]))
def check(path,other=None):
    start=perf_counter();C=model();P=C.compile(PROMPT)
    S=list(map(json.loads,Path(path).read_text().splitlines()));r,meta=S
    assert r['prefix_free']and r['exact']and r['resolved']and r['candidate_count']==len(C.M.A)
    D,_=C.all_rows(PROMPT,float('inf'));root=[direct(PROMPT,C,D,j)[1]for j in (False,True)]
    # Independent full raw parser + all historical interval and segmentation
    # replay per candidate ONLY in this one source-only control, not production.
    checks=0;values=[[],[]]
    for i,w in enumerate(C.M.A):
        raw=PROMPT+w;R,_=C.all_rows(raw,float('inf'))
        # Causal compiler branch table at each visited node must agree.
        B=dict(P.branch);j=0
        for k,c in enumerate(w):
            t=len(PROMPT)+k
            assert B.get(j)==R.get(t);checks+=1
            j=C.T.child[j][c]
        assert dict(P.pre)=={t:p for t,p in R.items()if t<len(PROMPT)}
        for k,key in enumerate(('base','semantic')):
            a,z=direct(raw,C,R,bool(k));z/=root[k];a/=root[k]
            o=r['scores'][i];assert q(o['exact_'+key])==z and q(o['exact_'+key+'_complete'])==a
            assert v(o[key],'lo')<=z<=v(o[key],'hi') and v(o[key+'_complete'],'lo')<=a<=v(o[key+'_complete'],'hi')
            values[k].append(z);checks+=4
    for k,key in enumerate(('base','semantic')):
        best=max(values[k]);assert r[key+'_best']==[i for i,v in enumerate(values[k])if v==best]
    if other:
        R,M=map(json.loads,Path(other).read_text().splitlines())
        for a,b in zip(r['scores'],R['scores']):
            for k in('base','semantic','base_complete','semantic_complete'):
                z=q(a['exact_'+k]);assert v(b[k],'lo')<=z<=v(b[k],'hi')
                if 'exact_'+k in b:assert a['exact_'+k]==b['exact_'+k]
                checks+=1
    result=dict(scope='actual parser/head/base CP, provisional gate1:1, one constructed synthetic prompt only; no fit or test',checks=checks,packet_meta=P.stats,root_censor_positive=True,native={k:v for k,v in r.items()if k!='scores'},aggregate=meta,independent_check_seconds=perf_counter()-start)
    print(json.dumps(result,sort_keys=True))
if __name__=='__main__':
    if sys.argv[1]=='prep':prep(sys.argv[2])
    elif sys.argv[1]=='check':check(*sys.argv[2:])
    else:raise ValueError('mode')

