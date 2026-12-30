"""Portable trained record-fold predictor: all mass is over raw byte continuations."""
import base64,collections,gzip,json,math,sys,time
from record_fold import bgtrain,bgp,read,rows,encode
def pack(bg,wire):
    x=[wire.hex(),[[list(k),n,z,sorted(c.items())] for k,(n,z,c) in sorted(bg.items())]]
    return gzip.compress(json.dumps(x,separators=(',',':')).encode(),mtime=0)
def unpack(b):
    w,rr=json.loads(gzip.decompress(b));w=bytes.fromhex(w)
    bg={tuple(k):(n,z,collections.Counter(dict(c))) for k,n,z,c in rr}
    if not w:return bg,None
    if w[0]!=1:raise ValueError("unsupported wire")
    o,i,a,k=w[1:5];ki=tuple(w[5:5+k]);v,l,r,rev,acc,g0,g1=w[5+k:]
    if o==i or not (1<=k<a) or len(set(ki+(v,)))!=k+1 or not all(0<=x<a for x in ki+(v,)) or rev not in (0,1) or acc>=k or max(g0,g1)>=4:raise ValueError("invalid schema")
    return bg,((o,i,a,ki,v,(l,r,rev,acc)),(g0,g1))
def ladd(a,b):
    if a==-math.inf:return b
    if b==-math.inf:return a
    return max(a,b)+math.log1p(math.exp(-abs(a-b)))
class Decoder:
    def __init__(self,bg,model,depth_cap=None):
        self.bg=bg;self.model=model;self.depth_cap=depth_cap
        self.hist=[256,256];self.mem={};self.row=bytearray()
        self.target=None;self.offset=0;self.lc=-math.inf;self.lb=0.;self.probes=0;self.read_depth=0
    def logp(self,b):
        p=self.lb+math.log(bgp(self.bg,self.hist,b))
        return ladd(p,self.lc) if self.target is not None and b==self.target[self.offset] else p
    def prob(self,b):return math.exp(self.logp(b))
    def vec(self):return [self.prob(b) for b in range(256)]
    def reset(self):
        self.target=None;self.lc=-math.inf;self.lb=0.;self.offset=0
    def observe(self,b):
        p=self.logp(b);match=self.target is not None and b==self.target[self.offset]
        if match:
            self.lc-=p;self.lb+=math.log(bgp(self.bg,self.hist,b))-p
            self.offset+=1
            if self.offset==len(self.target):self.reset()
        else:self.reset()
        self.hist=(self.hist+[b])[-2:]
        if self.model is not None:
            (o,i,a,ki,v,f),g=self.model
            if b==o:
                r=tuple(x for x in self.row.split(bytes([i])) if x);r=tuple(map(bytes,r));self.row.clear()
                if len(r)==a:self.mem[tuple(r[j] for j in ki)]=r[v]
                x,d=read(self.mem,r,f,len(ki),self.depth_cap);self.read_depth=d
                if x is not None and g[int(len(r)==a)]:
                    rate=g[int(len(r)==a)]/4
                    self.target=x+bytes([o]);self.offset=0;self.lc=math.log(rate);self.lb=math.log1p(-rate);self.probes+=1
                else:self.reset()
            else:self.row.append(b)
        return p
def logprob(bg,model,d,depth_cap=None):
    dec=Decoder(bg,model,depth_cap)
    return math.fsum(dec.observe(b) for b in d)
def assess_raw(bg,model,docs):
    n=0;lp=0;err=0.
    for d in docs:
        dec=Decoder(bg,model)
        for b in d:
            # Every observed prefix checked normalization on small first document; exact replay all.
            if n==0:err=max(err,abs(math.fsum(dec.vec())-1))
            lp+=dec.observe(b)
        n+=1
    return lp,err
def main(docsfile,resultfile,binaryfile):
    docs=[base64.b64decode(x) for x in json.load(open(docsfile))['docs_base64']]
    r=json.load(open(resultfile));w=bytes.fromhex(r['wire_hex']);bg=bgtrain(docs);b=pack(bg,w);bare=pack(bg,b'')
    open(binaryfile,'wb').write(b);g,m=unpack(b)
    assert pack(g,w)==b
    p,e=assess_raw(g,m,docs);q,_=assess_raw(g,None,docs)
    print(json.dumps(dict(wire_bytes=len(b),background_only_gzip_bytes=len(bare),stored_increment=len(b)-len(bare),standalone_program_bytes=len(w),replayed_gain=p-q,expected_gain=r['gain_nats'],normalization_first_document_max_abs=e,docs=len(docs),raw_bytes=sum(map(len,docs)),bpb=-p/(sum(map(len,docs))*math.log(2)),base_bpb=-q/(sum(map(len,docs))*math.log(2)),checkpoint_base64=base64.b64encode(b).decode())))
if __name__=='__main__':main(*sys.argv[1:])
