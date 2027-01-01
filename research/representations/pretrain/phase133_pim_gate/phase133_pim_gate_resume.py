"""Source-only actual PIM1 cold birth menu + shared static gate control.
No Python per-event posterior passes in this route. One packed static
profile derives a common gate; all operation offers independently
decoded/scored by actual diagonal native PIM1. Optional admissible
positive first-native branch proposals. Finite source menu, not global.
"""
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
from dataclasses import replace
import argparse,json,resource
import numpy as np
from phase131_dgr_frozen_ledger import (FrozenLedger,meta_source,sha,source_identity,atomic_bytes)
from pim_source_birth import birth_from_record
from portable_predictive_instrument import Limits,payload_bytes,shift
from pst_memory_bridge import Gate
from predictive_state_operations import Work,Refused
from semantic_shared_renewal_io import Unresolved
from signed_sequence_fit import Profile
from pim_gate_cells import Edge
from pim_gate_select import common_menu,path_menu
from pim_diag_native import score_diagonal

def pow2(m,e,cap):
    m=int(m);e=int(e)
    if m<=0 or max(m.bit_length()+max(e,0),1+max(-e,0))>cap:raise Refused('actual packed static rational limb cap')
    return F(m<<e)if e>=0 else F(m,1<<-e)

def static_profile(M,packet,W,records,bits,chunk_bytes,bit_cap):
    """Exact directed p buckets from immutable packed R32 target.
    Conservative mantissa rounding before grouping; profile itself
    may further outward coarsen on declared retention cap."""
    if M.bank.dims!=(1,):raise ValueError('actual dimension-one static control')
    V=np.frombuffer(packet.targets,dtype=np.dtype([('lm','<u8'),('le','<i8'),('hm','<u8'),('he','<i8')]))
    try:
        raw=np.frombuffer(packet.raw,dtype=np.uint8);N=len(raw)
        Q=Profile(bits,records);E={y:M.bank.modes[0].effect(y)[0][0]for y in M.bank.modes[0].D}
        # named temporary estimate per admitted chunk, not NumPy/RSS cap.
        item=8*16;K=chunk_bytes//item
        if K<1:raise Refused('actual static histogram chunk')
        b=min(64,bits);s=64-b;mask=np.uint64((1<<s)-1)
        Z=np.dtype([('lm','<u8'),('le','<i8'),('hm','<u8'),('he','<i8')])
        miss=0
        for l in range(0,N,K):
            h=min(N,l+K);Y=raw[l:h];P=V[l:h];found=0
            for y,e in E.items():
                if not e:continue
                j=np.flatnonzero(Y==y);found+=len(j)
                if not len(j):continue
                A=P[j];B=np.empty(len(j),dtype=Z)
                if s:
                    B['lm']=A['lm']>>np.uint64(s);B['hm']=(A['hm']>>np.uint64(s))+((A['hm']&mask)!=0)
                else:B['lm']=A['lm'];B['hm']=A['hm']
                B['le']=A['le']+s;B['he']=A['he']+s
                rows,counts=np.unique(B,return_counts=True)
                for z,n in zip(rows,counts):
                    p=pow2(z['lm'],z['le'],bit_cap);q=min(F(1),pow2(z['hm'],z['he'],bit_cap))
                    if not 0<p<=q:raise ValueError('actual positive R32 p bin')
                    Q.add(e/q,e/p,int(n))
                W.charge(len(j)+len(rows),len(Q.D),'packed static source histogram')
            miss+=h-l-found;W.charge(h-l,len(Q.D),'packed static source scan')
        Q.add(F(0),F(0),miss)
        return Q
    finally:
        V=raw=P=Y=None # release all mmap-backed NumPy views

class Static:
    def __init__(self,M,P,bits):self.M=M;self.A=(P,);self.edge=(Edge(None,True),);self.bits=bits
    def value(self,G,W):return self.A[0].value(G[0].rate,self.bits,W)

def grid_for(B,minimum,N,L):
    n=len(B.counts)
    if n==1:return minimum,'exact dimension-one'
    # Rounding regret bound <=8 bits (one physical byte), using
    # ln2>2/3. Grid is finite CP arithmetic, not performance fitting.
    D=max(minimum,(3*N*n*(2*shift(n)+1)+31)//32)
    if payload_bytes(n,D)*2<=L.state_bytes and D.bit_length()<=L.bits:return D,'one-byte path rounding tariff sufficient'
    if payload_bytes(n,minimum)*2<=L.state_bytes:return minimum,'sufficient bound physically deferred; actual finite grid'
    raise Refused('actual minimum model grid state cap')

def main():
    P=argparse.ArgumentParser()
    for k in ('cp','raw','meta','ledger','birth-plan','lib','out','out-cp'):P.add_argument('--'+k,required=True)
    for k in ('as-limit','memory','bit-cap','state-bytes','scratch-bytes','field-bits','work','records','profile-bytes'):P.add_argument('--'+k,type=int,required=True)
    P.add_argument('--seconds',type=float,required=True);P.add_argument('--log-entries',type=int,default=0);P.add_argument('--resume-static',required=True)
    a=P.parse_args();t0=perf_counter();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
    raw,O,S=meta_source(a.raw,a.meta);old=Path(a.cp).read_bytes()
    J=json.loads(Path(a.birth_plan).read_text())
    if J['source']!=S or J['old_cp_sha256']!=sha(old)or J['events']!=len(raw):raise ValueError('actual private birth/packet binding')
    bits=J['bits'];W=Work(a.work,a.records,a.seconds-(perf_counter()-t0));L=Limits(a.bit_cap,a.state_bytes,a.scratch_bytes,bits,W)
    best=old;gain=0;accepted=None;rows=[];partial=False;reason=None;Q=[]
    with FrozenLedger(a.ledger,old,raw,O,limbs=a.bit_cap)as packet:
        if packet.bits!=bits:raise ValueError('actual same log ledger scale')
        try:
            for v in J['candidates']:
                B=birth_from_record(v['birth'])
                if dict(B.source)!=S:raise ValueError('actual birth source')
                D,why=grid_for(B,v['minimum_grid'],len(raw),L);M=B.model(old,(D,),(Gate(1,0),))
                c,h=map(lambda q:F(*q),v['first_coeff'])
                Q.append((M,c,B.origin,why))
            static=[x for x in Q if x[0].bank.dims==(1,)]
            if not static:raise Refused('actual strong static point comparator absent')
            # Resume only the remaining candidates: actual strict static CP already
            # scored in the same source job before a concrete Python ABI failure.
            # Never repeat its source profile or replay. Bind exact private sidecar.
            V=json.loads(Path(a.resume_static+".json").read_text());cp0=Path(a.resume_static).read_bytes()
            if V['source']!=S or V['bits']!=bits or V['cp']!={'bytes':len(cp0),'sha256':sha(cp0)}:raise ValueError('actual prior verified static packet identity')
            A0=V['accepted'];g=Gate(*A0['gate']);ds=A0['score']
            M,c,tag,why=max(static,key=lambda x:x[1])
            fee=8*(len(cp0)-len(old))*(1<<bits)
            if A0['origin']!=tag or A0['grid']!=M.grids[0]or replace(M,gates=(g,)).wire()!=cp0 or ds['cp_bytes']!=len(cp0)or ds['fee']!=fee or ds['paid_lo']!=ds['raw_lo']-fee or ds['paid_hi']!=ds['raw_hi']-fee or ds['paid_lo']<=0 or ds['raw_lo']>ds['raw_hi']:raise ValueError('actual previously verified strict static control')
            best=cp0;gain=ds['paid_lo'];accepted=A0
            rows.append(dict(origin=tag,status='previous complete strict native decoded score; no repeated profile/replay',grid=M.grids[0],grid_rule=why,gate=(g.b,g.a),result=dict(complete=True,result=ds,previous_verified_sha256=sha(cp0))))
            order=sorted([x for x in Q if x[0] is not M],key=lambda x:x[1],reverse=True)
            for M,c,tag,why in order:
                A=replace(M,gates=(g,));cp=A.wire()
                if len(cp)-len(old)>packet.raw_upper//(8*(1<<bits)):
                    rows.append(dict(origin=tag,status='actual physical code ceiling'));continue
                # One common gate matched across operation alternatives.
                # First-branch positive path may add one actual code
                # candidate ONLY if analytic lower can pay its full fee.
                gates=[g]
                # Single type, nonterminal destination count exact.
                counts={0:len(raw)-sum(b>a for a,b in zip(O,O[1:]))}
                for l,V in path_menu(M,c,len(raw),a.field_bits,len(old)+packet.raw_upper//(8*(1<<bits)),W,bits,counts,L,admission_floor=gain):
                    if l>gain and V[0]!=g:gates.append(V[0])
                for H in gates:
                    rem=a.seconds-(perf_counter()-t0)
                    if rem<=0:raise Refused('actual complete native replay time exhausted')
                    cp=replace(M,gates=(H,)).wire()
                    T=Limits(a.bit_cap,a.state_bytes,a.scratch_bytes,bits)
                    R=score_diagonal(a.lib,cp,packet,raw,O,T,memory=a.memory,
                        packet_named_bytes=32*len(raw)+8*(len(raw)+1),seconds=rem,physical_limit=a.as_limit,log_entries=a.log_entries)
                    rows.append(dict(origin=tag,grid=M.grids[0],grid_rule=why,gate=(H.b,H.a),result=R))
                    if not R['complete']:partial=True;continue
                    d=R['result']
                    if d['paid_lo']>gain:
                        best=cp;gain=d['paid_lo'];accepted=dict(origin=tag,gate=(H.b,H.a),grid=M.grids[0],score=d)
                        # Preserve each meaningful strict decoded incumbent
                        # before a later full replay can exhaust watchdog.
                        q=str(a.out_cp)+'.verified.'+str(len(rows))
                        A0=atomic_bytes(q,cp)
                        atomic_bytes(q+'.json',(json.dumps(dict(cp=A0,source=S,bits=bits,accepted=accepted))+'\n').encode())
                        print(json.dumps(dict(verified=q,accepted=accepted)),flush=True)
        except (Refused,Unresolved,MemoryError)as e:partial=True;reason=str(e)
    out=dict(scope='resumed same finite source-born operation menu, previous verified static gate unchanged, no repeated static profile/score; other gates/grid/grammar unresolved',
        source=S,old_sha256=sha(old),bits=bits,rows=rows,accepted=accepted,cp_sha256=sha(best),cp_bytes=len(best),
        partial=partial,reason=reason,work=W.n,seconds=perf_counter()-t0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    atomic_bytes(a.out_cp,best);atomic_bytes(a.out,(json.dumps(out,indent=2)+'\n').encode())
    print(json.dumps({k:out[k]for k in ('scope','partial','reason','accepted','cp_bytes','seconds','peak_rss_kib')}),flush=True)
if __name__=='__main__':main()
