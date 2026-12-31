"""Lossless native feature dictionary reconstruction from nonzero policy code."""
import json,gzip,hashlib,sys
from gsm_action_planner import Policy
def fields(k):
 tag=k[:1];i=1;out=[]
 while i<len(k):
  n=0;s=0
  while True:
   x=k[i];i+=1;n|=(x&127)<<s
   if x<128:break
   s+=7
  out.append(k[i:i+n]);i+=n
 assert i==len(k)
 return tag,tuple(out)
def phrases_from_heads(H):
 P=set()
 for W in H.values():
  for k in W:
   tag,F=fields(k)
   if tag not in (b'F',b'K',b'T',b'U',b'V',b'j'):continue
   a,T=fields(F[-1])
   if a in (b'w',b'p'):P.add(T)
   elif a==b'L':
    assert T and T[-1]==b'\0'
    P.update(T[i:] for i in range(len(T)))
   elif a==b'R':
    assert T and T[0]==b'\0'
    P.update(T[:i] for i in range(1,len(T)+1))
   else:raise ValueError((tag,a))
 return P
def pack_compact(wire):
 d=json.loads(gzip.decompress(wire));H={h:{bytes.fromhex(k):v for k,v in W} for h,W in d['heads'].items()}
 derived=phrases_from_heads(H);old={tuple(bytes.fromhex(x) for x in p) for p in d['phrases']}
 assert derived<=old
 del d['phrases'];d['format']='QPA2'
 b=gzip.compress(json.dumps(d,separators=(',',':')).encode(),mtime=0)
 return b,len(old),len(derived)
def unpack_compact(wire):
 d=json.loads(gzip.decompress(wire));assert d.pop('format')=='QPA2'
 H={h:{bytes.fromhex(k):v for k,v in W} for h,W in d['heads'].items()}
 return Policy(phrases_from_heads(H),tuple(d['opset']),tuple(d['lit']),d['maxsteps'],H)
if __name__=='__main__':
 w=open(sys.argv[1],'rb').read();b,n,m=pack_compact(w);P=unpack_compact(b);open(sys.argv[2],'wb').write(b)
 print({'old_bytes':len(w),'new_bytes':len(b),'old_phrases':n,'derived_phrases':m,'sha256':hashlib.sha256(b).hexdigest()})
