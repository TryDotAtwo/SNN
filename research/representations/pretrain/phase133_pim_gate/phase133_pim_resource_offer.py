"""Actual source/resource derived native PIM gate offer; no labels/CP output."""
from pathlib import Path
from fractions import Fraction as F
from sys import getsizeof,maxsize
import json,math,resource
from pim_source_birth import birth_from_record
from portable_predictive_instrument import shift
from phase131_dgr_frozen_ledger import meta_source

def suggest(plan,report,raw,O,as_cap):
    B=[birth_from_record(x['birth'])for x in plan['candidates']];N=len(raw);u=report['arithmetic']['maximum_old_nll_bit_ceiling'];D=len(O)-1
    one=[b for b in B if b.bank.dims==(1,)];assert one
    # All actual dimension-one point controls in this menu. No observed labels exported.
    H=max(sum(raw.count(bytes((y,)))for y in b.bank.modes[0].D)for b in one);miss=N-H
    if miss<=0:raise ValueError('full support static point rate edge must be separate')
    # Concavity: optimum alpha<=H/N, derivative magnitude on that domain
    # <=(3/2)N*max(2^u,N/miss) bits per unit alpha. Dyadic gate grid
    # spacing paying <= one bit for discrete comparison; one extra bit for tickets.
    K=(2*N*max(1<<u,(N+miss-1)//miss)).bit_length();field=K+1
    bit=0;grids=[]
    for b,v in zip(B,plan['candidates']):
        n=len(b.counts);d=v['minimum_grid'] if n==1 else max(v['minimum_grid'],(3*N*n*(2*shift(n)+1)+31)//32)
        C=b.bank.modes[0].scale;U=max((x.mode.scale for _,x in b.overrides),default=1);zmax=d+shift(n)
        h=(n*zmax*C*U*(1<<(field+1))).bit_length();db=d.bit_length();p=u+65;k=h+db+4;w=max(p,k);r=2*w+2
        cov=max((2*max(abs(q).bit_length()for A in a for row in A for q in row)+(len(a)-1).bit_length()for mode in (b.bank.modes[0],*(x.mode for _,x in b.overrides))for _,a in mode.outputs),default=1)
        bit=max(bit,db+h+r+2,2*h+2,cov,zmax.bit_length());grids.append(d)
    # Size a conservative concrete Python record for directed ratio endpoints from
    # max admitted limb, tuple/count and a measured dict-entry share. Hard AS separately.
    big=(1<<bit)-1;F0=F(big,big-1);rec=getsizeof((F0,F0))+2*getsizeof(F0)+4*getsizeof(big)+getsizeof(N)
    D0={i:i for i in range(256)};dict_slot=(getsizeof(D0)-getsizeof({})+255)//256;rec+=dict_slot
    packet=32*N+8*(N+1);# Actual mapped packet, raw, model + Python resident AS, no duplicated native corpus.
    import os
    # Actual process VMS from /proc/self/statm; current raw already included.
    page=os.sysconf('SC_PAGE_SIZE');vms=int(Path('/proc/self/statm').read_text().split()[0])*page
    room=as_cap-vms-packet
    if room<=0:raise ValueError('actual process+packet cannot admit any PIM consumer')
    # Bound profile count and remaining per-chunk temporary by concrete record
    # estimate, exact actual hit count; leave one chunk per physical page.
    records=min(H+1,max(1,(room-2*page)//rec));profile_store=records*rec
    chunk=min(128*N,room-profile_store)
    if chunk<2*page:raise ValueError('no actual profile chunk headroom')
    # State/scratch ceilings are not allocations; native combined named cap
    # prevents both maxima coexisting. Profile objects remain live during replay,
    # so reserve only the actual remaining declared headroom for native state/scratch.
    native_room=max(page,room-profile_store)
    return dict(as_limit=as_cap,memory=as_cap,bit_cap=bit,state_bytes=native_room,scratch_bytes=native_room,
      field_bits=field,work=maxsize,records=records,profile_bytes=chunk,grid_max=max(grids),source_bytes=N,
      source_docs=len(O)-1,max_nll_ceiling=u,static_support_count=H,static_misses=miss,packet_bytes=packet,
      actual_preflight_vms=vms,profile_record_named_estimate=rec,profile_named_estimated_bytes=profile_store,
      scope='actual semantic and arithmetic geometry, conservative named profile estimate; hard AS and native combined cap authoritative; source gate finite tickets only')
if __name__=='__main__':
    import argparse,os,pim_native_gate_driver # same actual consumer module residency
    P=argparse.ArgumentParser();P.add_argument('--reserve-existing-as',type=int,default=0);P.add_argument('--max-as-limit',type=int,required=True);a=P.parse_args()
    page=os.sysconf('SC_PAGE_SIZE');avail=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:'))
    cap=min(a.max_as_limit,max(0,((avail-a.reserve_existing_as)//page)*page))
    raw,O,_=meta_source('phase123_wikitext_train.raw','phase123_wikitext_train_meta.json');p=json.load(open('phase131_pim_birth.private.json'));q=json.load(open('phase131_pim_birth.json'));r=suggest(p,q,raw,O,cap);r.update(measured_mem_available=avail,reserved_existing_as=a.reserve_existing_as);print(json.dumps(r))
