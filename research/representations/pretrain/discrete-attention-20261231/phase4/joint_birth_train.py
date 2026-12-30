import joint_birth_codec as codec
import joint_birth as jb
import categorical as cat
import raw_residual_specialist as R
import json,time,math,base64,sys
docs=[base64.b64decode(x) for x in json.load(open(sys.argv[1]))['docs_base64']]
base=R._bases(docs,2)
for name,src in [('lag2',None),('kmp',{"delimiters":[101],"slots":3,"write":[["h",1],["h",1],["h",0]],"read":["g",["h",0],["h",0]]})]:
    start=time.monotonic();rows=[]
    for d in docs:
        Z=R._features(d,1);V=cat.trace(src,d) if src else [None,None,*d][0:len(d)]
        rows.extend(zip(Z,V,d,R.base_probs(base,2,d)))
    prep=time.monotonic()-start;t=time.monotonic()
    cp,diag=jb.fit(rows,4,9+2,8+8,overhead_bits=9+9+1,lp_time=13.125/2)
    d=math.fsum(math.log1p(cp['gate'].get(str(z),0)/4*(int(cp['decoder'].get(str(v))==y)/p-1)) for z,v,y,p in rows if str(v) in cp['decoder'])
    assert abs(d-diag['raw_gain'])<1e-7,(d,diag)
    delta,nbits=codec.encode(src,cp);unpacked,check=codec.decode(delta);assert check==cp
    if src:assert unpacked==src
    codec_gain=math.fsum(math.fsum(lp-math.log(p) for lp,p in zip(codec.logprobs(delta,base,doc),R.base_probs(base,2,doc))) for doc in docs)
    assert abs(codec_gain-d)<1e-8,(codec_gain,d)
    sourceprice=len(json.dumps(src,separators=(',',':')).encode())*8 if src else 0
    print(json.dumps(dict(name=name,packed_hex=delta.hex(),encoded_bits=nbits,codec_gain_nats=codec_gain,cp=cp,diag=diag,bytes=sum(map(len,docs)),elapsed_s=time.monotonic()-t,prep_s=prep,literal_source_bits=sourceprice,after_source_net=diag['feasible_net']-sourceprice*math.log(2),after_source_upper=diag['upper_net']-sourceprice*math.log(2))),flush=True)
