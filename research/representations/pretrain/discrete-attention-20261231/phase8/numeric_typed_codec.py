"""Bit-packed reachable typed states, same exact SBN1 probabilities and transition law."""
from numeric_decoder import parse_sbn,Reader,parity
import hashlib,json,sys,struct
def maskfixed(bank,prev):
    if prev==256:return 0,0
    mask=sum(int(M!=0 or (parity(G&prev)^p)!=0)<<j for j,(B,M,G,p) in enumerate(bank))
    fixed=sum((parity(B&prev)<<j) for j,(B,M,G,p) in enumerate(bank))&~mask
    return mask,fixed
def gather(z,m):
    r=0;i=0
    while m:
        lo=m&-m
        if z&lo:r|=1<<i
        m^=lo;i+=1
    return r
def scatter(z,m):
    r=0;i=0
    while m:
        lo=m&-m
        if z>>i&1:r|=lo
        m^=lo;i+=1
    return r
class BW:
    def __init__(self):self.out=bytearray();self.a=0;self.n=0;self.bits=0
    def put(self,v,k):
        assert 0<=v<1<<k
        self.bits+=k;self.a|=v<<self.n;self.n+=k
        while self.n>=8:self.out.append(self.a&255);self.a>>=8;self.n-=8
    def finish(self):
        if self.n:self.out.append(self.a)
        return bytes(self.out)
class BR:
    def __init__(self,s):self.s=s;self.p=0
    def take(self,n):
        v=0
        for i in range(n):v|=((self.s[self.p//8]>>(self.p%8))&1)<<i;self.p+=1
        return v
def fields(raw):
    mode,n,bank,q0,q1,ext=parse_sbn(raw);assert mode==1
    # prefix contains unchanged original transition and shared bit-tree probability heads.
    offset=4+1+1+4*n+255+4+3*len(q1)
    return n,bank,ext,raw[:offset]
def encode(raw):
    n,bank,ext,pref=fields(raw);w=BW();count=0;dropped=0;bits=0
    for (c,z),q in sorted(ext.items()):
        m,f=maskfixed(bank,c//255)
        if z&~m!=f:dropped+=1;continue
        w.put(c,16);w.put(gather(z,m),m.bit_count());w.put(q,8);count+=1;bits+=m.bit_count()
    return b'SBC1'+pref[4:]+struct.pack('<I',count)+w.finish(),dict(records=count,dropped_unreachable=dropped,state_code_bits=bits,record_payload_bits=w.bits)
def expand(cp):
    assert cp[:4]==b'SBC1'
    # Parse original fixed prefix without ext records for common grammar provenance.
    r=Reader(cp);r.take(4);mode,n=r.u(1),r.u(1);assert mode==1
    bank=[tuple(r.u(1) for _ in range(4)) for j in range(n)];r.take(255)
    m=r.u(4);r.take(3*m);p=r.p;cnt=r.u(4);br=BR(cp[r.p:]);out=bytearray(b'SBN1'+cp[4:p]+struct.pack('<I',cnt))
    for _ in range(cnt):
        c=br.take(16);mask,f=maskfixed(bank,c//255);z=f|scatter(br.take(mask.bit_count()),mask);q=br.take(8)
        out+=struct.pack('<HBB',c,z,q)
    assert len(cp)-r.p==(br.p+7)//8
    return bytes(out)
def main(p):
    raw=open(p,'rb').read();cp,z=encode(raw);a=parse_sbn(raw);b=parse_sbn(expand(cp))
    assert a[:5]==b[:5]
    # Compare entire reachable head dictionary, excluding only mathematically impossible typed states.
    assert {(c,s):q for (c,s),q in a[5].items() if s&~maskfixed(a[2],c//255)[0]==maskfixed(a[2],c//255)[1]}==b[5]
    assert encode(expand(cp))[0]==cp
    open('typed_recurrent_compact.bin','wb').write(cp)
    print(json.dumps(dict(old_bytes=len(raw),new_bytes=len(cp),saved_bytes=len(raw)-len(cp),old_sha=hashlib.sha256(raw).hexdigest(),new_sha=hashlib.sha256(cp).hexdigest(),roundtrip_reachable_heads_exact=True,**z),indent=2))
if __name__=='__main__':main(sys.argv[1])
