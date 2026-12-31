"""Shared canonical latent query span binding, total deterministic table operations.
No SQL, gold role, or target-dependent candidate generation.
"""
import json, math, re, sys, time, hashlib, struct, base64
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as Q
import numpy as np
from multiworld_role_learner import read
from native_span_roles import terms,spans,role_sets
from wtq_grouped_attention import Base
OPS=('cell_first_first','cell_first_last','cell_last_first','cell_last_last',
     'count_rows','count_cols','count_cells','numeric_sum','numeric_min','numeric_max','numeric_mean')
NUM=re.compile(rb'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)')
def number(s):
    v=s.strip()
    if not NUM.fullmatch(v):return None
    try:return Q(v.decode('ascii'))
    except (ValueError,OverflowError):return None
def canonical(v):
    if v.denominator==1:return str(v.numerator).encode()
    d=v.denominator;p=0;q=0
    while d%2==0:d//=2;p+=1
    while d%5==0:d//=5;q+=1
    if d!=1:return (str(v.numerator)+'/'+str(v.denominator)).encode()
    n=max(p,q);a=abs(v.numerator)*(2**(n-p))*(5**(n-q));s=str(a).zfill(n+1);return (('-' if v<0 else '')+s[:-n]+'.'+s[-n:]).encode()
def outputs(T,Z,r,c):
    out=[T[r[0]][c[0]],T[r[0]][c[-1]],T[r[-1]][c[0]],T[r[-1]][c[-1]],
         str(len(r)).encode(),str(len(c)).encode(),str(len(r)*len(c)).encode()]
    v=[Z[i][j]for i in r for j in c];ok=v and all(x is not None for x in v)
    if ok:out.extend(map(canonical,(sum(v),min(v),max(v),sum(v)/len(v))))
    else:out.extend([b'']*4)
    assert len(out)==len(OPS);return out
def group(q,W):
    t=terms(q);L=len(t);S=[(0,0)]+[(i,j)for i in range(L)for j in range(i+1,L+1)]
    F=np.array([(j-i,i,L-j,sum(len(x.encode('utf-8'))for x in t[i:j]),sum(x.isdecimal()for x in t[i:j]),len(set(t[i:j])))for i,j in S],np.int32)
    rr=[];cc=[];tables=[];nums=[]
    for raw,_ in W:
        T=[r.split(b'\t')for r in raw.splitlines()];R=len(T);C=len(T[0]);assert R and C and all(len(r)==C for r in T)
        V=[x for r in T for x in r];row=[i//C for i in range(R*C)];col=[i%C for i in range(R*C)];head=[i<C for i in range(R*C)]
        X=spans(q,V,row,col,head);sets=role_sets(X,row,col,head);M={(s.start,s.end):g for s,g in zip(X,sets)}
        d=M[(0,0)];rr.append([M.get(s,d)[1]for s in S]);cc.append([M.get(s,d)[3]for s in S]);tables.append(T);nums.append([[number(v)for v in r]for r in T])
    def quotient(z):
        tab={};cls=[];unique=[]
        for i,a in enumerate(zip(*z)):
            if a not in tab:tab[a]=len(unique);unique.append(a)
            cls.append(tab[a])
        return np.array(cls,np.int32),unique
    I,A=quotient(rr);J,B=quotient(cc)
    return F,I,J,A,B,tables,nums
def build(path,out):
    st=time.perf_counter();D=read(path);B=Base([(q,'',y,g)for g,q,W in D for _,y in W]);base=Path('squall_multiworld_base.bin').read_bytes();assert B.wire()==base
    F=[];Sg=[];Ri=[];Ci=[];Rg=[];Cg=[];pairR=[];pairC=[];pairG=[];masks=[];r0=c0=0;logB=[];cover=np.zeros(len(OPS),int);native=all4=0;worlds=0;rawp=0
    for gi,(g,q,W)in enumerate(D):
        X,I,J,A,C,T,Z=group(q,W);assert len(W)==4;F.extend(X);Sg.extend([gi]*len(X));Ri.extend(r0+I);Ci.extend(c0+J);Rg.extend([gi]*len(A));Cg.extend([gi]*len(C));L=[]
        targets=[y for _,y in W];logB.append([B.log(y)for y in targets]);joint=False;maskAll=0
        for i,aa in enumerate(A):
            for j,cc in enumerate(C):
                o=[outputs(t,z,r,c)for t,z,r,c in zip(T,Z,aa,cc)];m=np.array([sum((1<<w)for w in range(4)if o[w][k]==targets[w])for k in range(len(OPS))],np.uint8)
                pairR.append(r0+i);pairC.append(c0+j);pairG.append(gi);masks.append(m);L.append(m)
        z=np.bitwise_or.reduce(np.array(L),axis=0);maskAll=int(np.bitwise_or.reduce(z));joint=any(np.any(x==15)for x in L);all4+=joint;native+=maskAll.bit_count();worlds+=4
        for k in range(len(OPS)):cover[k]+=int(z[k]).bit_count()
        r0+=len(A);c0+=len(C);rawp+=len(X)**2*len(OPS)
        if gi%100==0:print('PREP',gi,'quotient_pairs',len(pairR),'elapsed',time.perf_counter()-st,flush=True)
    np.savez_compressed(out+'.npz',F=np.asarray(F,np.int32),Sg=np.asarray(Sg,np.int32),Ri=np.asarray(Ri,np.int32),Ci=np.asarray(Ci,np.int32),Rg=np.asarray(Rg,np.int32),Cg=np.asarray(Cg,np.int32),pairR=np.asarray(pairR,np.int32),pairC=np.asarray(pairC,np.int32),pairG=np.asarray(pairG,np.int32),masks=np.asarray(masks,np.uint8),logB=np.asarray(logB,np.float64))
    R=dict(groups=len(D),worlds=worlds,span_occurrences=len(F),row_classes=r0,col_classes=c0,quotient_pairs=len(pairR),unquotiented_pairs_times_ops=rawp,ops=OPS,per_op_world_support=cover.tolist(),union_world_support=native,joint_all4_support=all4,seconds=time.perf_counter()-st,scope='FIT support only; no heldout; all query spans and operators enumerated independent of targets; target compares only post-execution outcomes')
    Path(out+'.json').write_text(json.dumps(R,indent=2));print(R,flush=True)
if __name__=='__main__':build(sys.argv[1],sys.argv[2])
