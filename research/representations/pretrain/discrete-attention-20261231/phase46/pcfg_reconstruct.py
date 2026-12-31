"""Reconstruct frozen NGP1 checkpoint from pinned official TRAIN and compact model delta."""
from pathlib import Path
from pcfg_protocol import pairs
from synchronous_macro import tok
from nominal_slice import Orbit,mobile_candidates
from nominal_grammar import SliceRule,wire,read
import hashlib,json,zlib,base64,argparse
p=argparse.ArgumentParser();p.add_argument('src');p.add_argument('tgt');p.add_argument('delta');p.add_argument('out');a=p.parse_args()
sha=lambda b:hashlib.sha256(b).hexdigest()
R=json.loads(Path(a.delta).read_text())
assert sha(Path(a.src).read_bytes())==R['train_src_sha256'] and sha(Path(a.tgt).read_bytes())==R['train_tgt_sha256']
P=pairs(a.src,a.tgt);v,T,_=tok(P);O=Orbit(len(v),mobile_candidates(list(T.items())));D=O.dictionary(list(T.items()));assert D is not None
L={x:y for x,y in D.items()if not(x and all(z>=O.base for z in x)and x==y)}
assert sha(wire(v,O,L,[],True))==R['baseline_sha256']
keys=sorted(L);assert len(keys)==R['baseline_entries'];mask=zlib.decompress(base64.b64decode(R['retained_mask_zlib_b64']));assert len(mask)==(len(keys)+7)//8
L={x:L[x]for i,x in enumerate(keys)if mask[i//8]>>(i%8)&1}
rules=[SliceRule(tuple(map(tuple,z['src'])),tuple(map(tuple,z['out'])),z['encoding'])for z in R['rules']]
b=wire(v,O,L,rules,True);assert sha(b)==R['model_sha256']
vv,G=read(b);assert vv==v;Path(a.out).write_bytes(b)
print('reconstructed exact SHA',sha(b),'bytes',len(b))
