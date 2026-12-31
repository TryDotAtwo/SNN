"""Scope controls only: synthetic raw, no old held-out inputs or optimization."""
import random,json
from tz_offers import Sources
from tape_sources import TapeSources
from tape_index import IndexedTape
def role(k):
 b,m=k;return bytes([b])+ (b'\0' if m is None else bytes([1+len(m)])+m)
def wire(S,d,ls,a,ns,mode):
 fw=b'F'+bytes([len(S)])+bytes(sorted(S));p=b'TO1'+bytes([len(fw)])+fw+bytes([d,len(ls)])
 p+=b''.join(role(k)+bytes([j]) for k,j in ls.items());p+=bytes([mode])
 if mode:p+=role(a)+bytes([len(ns)])+b''.join(role(k)+bytes([j]) for k,j in ns.items())
 return p
def check(wire_file=None):
 rnd=random.Random(121);n=q=m=byte=mx=nm=0;som=False;ih=ir=ib=0
 for d in [1,2]:
  for mode in [0,1,2]:
   for j in range(36):
    S={0,1};parts=[[bytes([k]) for k in (2,3)]+[b'\2\2',b'\3\2',b'\3\2\2'],[bytes([k]) for k in (0,1)]+[b'\0\0',b'\1\0',b'\1\0\0']]
    options=[(k,h) for k in (0,1) for h in [None]+parts[(k+d)%2]];a=rnd.choice(options);adm={k:rnd.randrange(1,256) for k in options if rnd.randrange(2)==0};adm[a]=128
    ls={k:rnd.randrange(1,256) for k in options if rnd.randrange(2)==0};w=wire(S,d,ls,a,adm,mode)
    tape=bytearray();s=Sources(w);z=TapeSources(w,tape);idx=[IndexedTape(w,tape,bgt,255) for bgt in (5,25)]
    seq=[rnd.choice(parts[(i+j)%2]) for i in range(100)];c=b''.join(seq)
    for x in c:
     tape.append(x);s.observe(x);z.observe(x);u,v=s.offers();assert (u,v)==z.offers(),(d,mode,j,x,len(tape))
     for ix in idx:ix.observe(x);assert ix.offers()==(u,v)
     n+=1;q+=v[0] is not None
    ih+=sum(ix.hits for ix in idx);ir+=sum(ix.refresh for ix in idx);ib+=sum(ix.backbytes for ix in idx)
    m+=z.scans;byte+=z.backbytes;mx=max(mx,z.maxback);nm+=len(s.obj);som|=a in adm and z.scans>0
 if wire_file:
  # Frozen program ABI smoke using synthetic alternating random IEEE-independent bytes only.
  w=bytes.fromhex(json.load(open(wire_file))['key']);tape=bytearray();s=Sources(w);z=TapeSources(w,tape)
  for x in (rnd.randrange(256) for _ in range(1000)):
   tape.append(x);s.observe(x);z.observe(x);assert s.offers()==z.offers()
 assert q and m and som
 return dict(raw_prefixes=n,positive_native_offer_prefixes=q,reverse_queries=m,reverse_run_bytes_inspected=byte,max_reverse_run_bytes=mx,total_full_tables_keys=nm,index_hits=ih,index_refresh=ir,packed_backward_bytes_two_arms=ib)
if __name__=='__main__':print(check())
