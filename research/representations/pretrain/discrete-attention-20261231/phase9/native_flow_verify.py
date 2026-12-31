import sys,hashlib,json,base64,random,time,math
from native_flow_bench import data
from native_flow import baserows,prepare,mix_data,flow
from native_flow_codec import pack,unpack,LM
def verify(head):
 tr,te=data();B=baserows(tr);D=set(head['mask']);r=head['rate'];mode=head['mode'];h={int(k):v for k,v in head['entries'].items()};cp=pack(B,D,r,mode,h);basecp=pack(B,D,r,'off',{})
 b,d,rr,mm,hh=unpack(cp);assert b==B and d==D and rr==r and mm==mode and hh==h
 lm=LM(cp);Y=prepare(te,B,D);m,_=mix_data(Y,r);ref=flow(Y,r,mode,h);gain=0.;i=0;norm=0.;t0=time.perf_counter()
 for raw in te:
    lm.reset()
    for x in raw:
        p=lm.probabilities();norm=max(norm,abs(sum(p)-1));gain+=math.log(p[x]/m[i]);i+=1;lm.observe(x)
 assert abs(gain-ref)<1e-8 and norm<1e-11
 rng=random.Random(3383);lm.reset();out=bytearray()
 for t in range(4096):
    x=lm.sample(rng);out.append(x);lm.observe(x)
 return dict(checkpoint_bytes=len(cp),common_off_compressed_bytes=len(basecp),sha256=hashlib.sha256(cp).hexdigest(),raw_eval_bytes=i,eval_gain_independent_stream=gain,mass_max_error=norm,seed3383_sample4096_sha=hashlib.sha256(out).hexdigest(),seconds=time.perf_counter()-t0,contents_b64=base64.b64encode(cp).decode())
