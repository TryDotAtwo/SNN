import sys,types,base64,json,hashlib
from pretrain_record_objects_source import get
from pretrain_record_objects_memory import Memory
from pretrain_record_objects_fit import unpack
from pretrain_record_objects_offer import Offer
D,_=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878');wire=base64.b64decode('T0gxLAkDY29tBGRhdGECaWQEaW5mbwRwbGF5BHJhZGoFc3RhcnQDc3ViB3ZlcnNpb25STzENAgABBAD/BAIBCQEdBAMCBAOEBwEBBwHlBwIDAAECAcoHAwMAAQMBIgcEAgcEFAkDAQAD4gkEADt0CgEBCgENCgIDAAECAf8KBAMAAQQB/woFAwkDBQTV');head=base64.b64decode('Uk8xDQIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAwABAgHKBwMDAAEDASIHBAIHBBQJAwEAA+IJBAA7dAoBAQoBDQoCAwABAgH/CgQDAAEEAf8KBQMJAwUE1Q==');H=unpack(head);s=Offer(wire);G=types.SimpleNamespace(typ=lambda x:s.tags.get(x,1));n=fields=live=0
for d in D:
 s.reset();M=Memory(G);p=[];w=bytearray();v=None;j=0
 for x in d:
  if not w:
   ctx=G.typ(p[0]) if p else 2,len(p);pr,j=H.get(ctx,(None,0));v,_=M.read(pr,p);j=j if v is not None else 0
   assert s.offer()==(v,j,(44,10));fields+=1;live+=v is not None
  else:assert s.offer() is None
  assert s.pending()==(v,j,len(w),v is not None and v.startswith(w))
  s.observe(x);n+=1
  if x in (44,10):
   z=bytes(w);w.clear();M.field(z);p.append(z)
   if x==10:M.record(p);p=[]
  else:w.append(x)
print(json.dumps(dict(wire_bytes=len(wire),sha256=hashlib.sha256(wire).hexdigest(),documents=len(D),raw_bytes_checked=n,starts_checked=fields,active_at_starts=live)))
