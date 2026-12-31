"""Independent exact dictionary elimination and raw checkpoint for QPA1.
Uses only a frozen policy's selected keys; never refits or reads heldout data.
The known gsm_action_planner.Policy, features, and native op ABI are shared.
"""
import sys,hashlib,json,gzip
from gsm_action_planner import Policy
from gsm_arithmetic_deploy import Cursor
from gsm_raw_arithmetic import uv,field
HEADS=('op','ref','literal')
LEXICAL_GLOBAL={ord('F'),ord('K'),ord('V'),ord('j')}
LEXICAL_ANCHOR={ord('T'),ord('U')}
# A key is one tag byte followed by length-prefixed raw fields (K).
def splitkey(k):
    if not k:raise ValueError('empty key')
    r=Cursor(k[1:]);v=[]
    while r.i<len(r.b):v.append(r.field())
    return k[0],v
def required(heads):
    R=set()
    for h,W in heads.items():
        if h not in HEADS:raise ValueError('unknown head')
        for k,sgn in W.items():
            if sgn not in (-1,1):raise ValueError('nonternary weight')
            t,v=splitkey(k)
            if t not in LEXICAL_GLOBAL|LEXICAL_ANCHOR:continue
            if not v:raise ValueError('missing nested key')
            nt,p=splitkey(v[-1]);p=tuple(p)
            if t in LEXICAL_GLOBAL:
                if (nt,len(p)) not in ((ord('w'),1),(ord('p'),2)):raise ValueError('global lexical tag')
                R.add(p)
            elif nt==ord('L'):
                if not p or p[-1]!=b'\0':raise ValueError('anchor L')
                R.update(p[i:] for i in range(len(p)))
            elif nt==ord('R'):
                if not p or p[0]!=b'\0':raise ValueError('anchor R')
                R.update(p[:i+1] for i in range(len(p)))
            else:raise ValueError('anchor lexical tag')
    return R
def compact(P):
    R=required(P.heads)
    if not R<=set(P.phrases):raise ValueError('selected lexical key not in original causal phrase dictionary')
    return Policy(R,P.opset,P.lit,P.maxsteps,P.heads)
def pack(P):
    # Explicit full ABI framing. No dictionary beyond selected keys.
    P=compact(P)
    out=bytearray(b'QPA2')+uv(P.maxsteps)+uv(len(P.opset))+bytes(P.opset)+uv(len(P.lit))
    for x in P.lit:out+=field(str(x).encode())
    for h in HEADS:
        W=P.heads[h];out+=uv(len(W))
        for k,w in sorted(W.items()):out+=field(k)+bytes([int(w>0)])
    return bytes(out)
def unpack(w):
    r=Cursor(w)
    if r.take(4)!=b'QPA2':raise ValueError('magic')
    m=r.u();op=tuple(r.take(r.u()));lit=tuple(r.field().decode() for _ in range(r.u()));H={}
    for h in HEADS:
        W={}
        for _ in range(r.u()):
            k=r.field();sgn=r.take(1)[0]
            if sgn not in (0,1) or k in W:raise ValueError('invalid weight/duplicate')
            W[k]=1 if sgn else -1
        H[h]=W
    if r.i!=len(w):raise ValueError('trailing')
    return Policy(required(H),op,lit,m,H)
def selfcheck():
    from gsm_action_planner import K
    p=(b'four',b'\0');r=(b'\0',b'cats')
    # All original required downward-closure prerequisites and one unused phrase.
    d={p,(b'\0',),r,(b'other',),(b'cats',)}
    H={'op':{K(b'F',0,K(b'w',b'cats')):1},'ref':{K(b'T',0,0,K(b'L',*p)):1,K(b'U',1,K(b'R',*r)):-1},'literal':{}}
    P=Policy(d,(0,10),('1',),2,H)
    w=pack(P);Q=unpack(w);assert pack(Q)==w
    assert Q.phrases=={p,r,(b'\0',),(b'cats',)}
    assert Q.heads==P.heads and Q.opset==P.opset and Q.lit==P.lit
    # Both policies can only differ on unused lexical feature keys with zero weight.
    for q in (b'four 2 cats',b'none',b'2 cats 4 cats',b'four 7 other cats'):
        assert P.predict(q)==Q.predict(q)
    return True
if __name__=='__main__':
    assert selfcheck()
    if len(sys.argv)>1:
        source=open(sys.argv[1],'rb').read();P=Policy.unpack(source);w=pack(P);Q=unpack(w)
        assert pack(Q)==w
        b=gzip.compress(w,mtime=0)
        print(json.dumps({'old_bytes':len(source),'key_raw_wire_bytes':len(w),'key_gzip_wire_bytes':len(b),'old_phrases':len(P.phrases),'needed_phrases':len(Q.phrases),'selected_body_bytes':sum(len(field(k))+1 for W in P.heads.values() for k in W),'raw_sha256':hashlib.sha256(w).hexdigest(),'gzip_sha256':hashlib.sha256(b).hexdigest()}))
