import categorical as cat
import raw_residual_specialist as R
import json,math,time,base64,gzip,hashlib
import clutrr_driver as driver
rows,_=driver.get('train')
docs=[p+y for p,y in rows]
b=R._bases(docs,2);bg=-math.fsum(math.log(p) for d in docs for p in R.base_probs(b,2,d));assert abs(bg-97513.0918)<.001
for name,src in [('lex',None),('joint',{"delimiters":[101],"slots":3,"write":[["h",1],["h",1],["h",0]],"read":["g",["h",0],["h",0]]})]:
    start=time.monotonic();cp,diag=cat.train(docs,b,2,src,context=1,D=4,max_cells=23);duration=time.monotonic()-start
    raw=json.dumps(cp,separators=(',',':'),sort_keys=True).encode();zipped=gzip.compress(raw,mtime=0)
    cp=json.loads(raw);nll=-math.fsum(k for d in docs for k in cat.logprobs(cp,d))
    assert abs(bg-nll-diag['fit_gain_nats_float'])<1e-8
    print(json.dumps(dict(name=name,diag=diag,source=src,cells=cp['cells'],bg=bg,nll=nll,bpb=nll/math.log(2)/sum(map(len,docs)),seconds=duration,bytes=len(raw),gzip_bytes=len(zipped),sha=hashlib.sha256(raw).hexdigest(),blob=base64.b64encode(zipped).decode())),flush=True)
