import base64,json,hashlib,math,time,collections,sys
import numpy as np
p=sys.argv[1];docs=[base64.b64decode(x) for x in json.load(open(p))['docs_base64']]
h=hashlib.sha256()
for d in docs:h.update(len(d).to_bytes(8,'little'));h.update(d)
assert h.hexdigest()=='ebc2e21a3d9f2abe08ea22b908facd7e386de6d905ec59073f31564a5dacfa5a'
t=time.perf_counter();C=np.zeros((257,256),dtype=np.int64)
for d in docs:
 y=np.frombuffer(d,dtype=np.uint8).astype(np.int64);prev=np.r_[256,y[:-1]]
 C+=np.bincount(prev*256+y,minlength=257*256).reshape(257,256)
N=C.sum(0);un=(N+.5)/(N.sum()+128);B=np.zeros_like(C,dtype=float)
for p in range(257):
 n=C[p].sum();k=np.count_nonzero(C[p]);B[p]=(C[p]+k*un)/(n+k) if n+k else un
def check(w):
 b=bytes.fromhex(w);assert b[:4]==b'RTS1' and len(b)==7+2*b[6]
 mode,tick,k=b[4:7];U=dict(zip(b[7::2],b[8::2]));V=set(U.values());assert len(set(b[7:]))==2*k
 a=tick/256;lg=[];active=hits=empty=peak=0
 for d in docs:
  st=[];prev=256
  for y in d:
   if y in V:
    if st:
     active+=1;match=st[-1]==y;hits+=match
     ratio=(sum(B[prev,z] for z in V)/B[prev,y]) if match else 0.
     lg.append(math.log1p(a*(ratio-1)))
     if mode!=2:st.pop()
    else:empty+=1
   elif y in U:
    if mode==0:st.append(U[y])
    else:st[:]=[U[y]]
    peak=max(peak,len(st))
   prev=y
 return dict(wire=w,mode=mode,bytes=len(b),gain_nats=math.fsum(lg),active_closes=active,matches=hits,empty_closes=empty,peak_depth=peak)
out={k:check(w) for k,w in {'stack':'5254533100ff0328295b5d7b7d','clear_same':'5254533101ff0328295b5d7b7d','clear_best':'5254533101af0428295b5d7b7d6e69','sticky':'5254533102c10328295b5d7b7d'}.items()}
assert max(abs(out[k]['gain_nats']-v) for k,v in {'stack':23527.85172590728,'clear_same':17534.48152529656,'clear_best':17566.513199222594,'sticky':12058.345863977986}.items())<1e-8
print(json.dumps(dict(train_digest=h.hexdigest(),docs=len(docs),bytes=sum(map(len,docs)),normalization_error=float(np.max(np.abs(B.sum(1)-1))),results=out,wall_s=time.perf_counter()-t,eval_opened=False),indent=2))
