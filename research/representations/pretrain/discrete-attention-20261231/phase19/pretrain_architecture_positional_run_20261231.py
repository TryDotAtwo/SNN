#!/usr/bin/env python3
"""PRA1 reproduced training or frozen replay. Place shared component files in the same directory."""
import argparse, pathlib,json
p=argparse.ArgumentParser();p.add_argument('mode',choices=('train','replay'));p.add_argument('--dir',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent);args=p.parse_args()
r=args.dir
def sibling(label,ext):return r/f'pretrain_architecture_positional_{label}_20261231.{ext}'
for part in ['source','background','atoms','whole_steps','codec','eval']:
    f=sibling(part,'py');exec(compile(f.read_text(),str(f),'exec'),globals())
P=4096
if args.mode=='train':
    raw,_=source('base');cal,_=source('train');bg,z,B=train_bg(raw,cal,P);lag,li=fitadd(cal,B,P,True)
    w,steps=fitadd(cal,B,P,False);wr,joint=fitpos(cal,B,P,False,w)
    print(json.dumps(dict(base_sha=hashlib.sha256(bg).hexdigest(),background=z,lag_wire=packpos(lag).hex(),joint=joint,runs=steps),indent=2))
else:
    spec=json.loads(sibling('base','json').read_text());zz=json.loads(sibling('frozen','json').read_text())
    encoded=''.join((r/f).read_text().strip() for f in spec['zlib_b64_concat']);bg=zlib.decompress(base64.b64decode(encoded))
    if hashlib.sha256(bg).hexdigest()!=spec['sha256'] or spec['sha256']!=zz['base_sha']:raise ValueError('wrong shared base')
    raw,_=source('test');out=verify_eval(raw,bg,bytes.fromhex(zz['final']['whex']),zz['order2_ticket'],P)
    print(json.dumps(out,indent=2))
