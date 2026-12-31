import base64,gzip,hashlib,json,time,resource
from pathlib import Path
from gsm_raw_arithmetic import docload
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
from pretrain_value_arithmetic_bridge import ValueLM
from pretrain_value_eval import eval as frozen_eval

def sha(x):return hashlib.sha256(x).hexdigest()
base=Path('gsm_base.bin').read_bytes();assert sha(base)=='c4ba8535702c331ab7dbe202fe61b33a09fd5db6df72a1def867461e6d55573c'
grammar=Path('gsm_joint.bin').read_bytes();assert sha(grammar)=='3d394007e7eb936612f29f12d1a24373f6523c152aba11d97b905ee4ec322b4f'
w=json.load(open('critic_gsm_eval/pretrain_value_wires.json'))
l=gzip.decompress(base64.b64decode(w['lex']));a=gzip.decompress(base64.b64decode(w['full']))
assert sha(l)==w['lex_sha256']=='5abce4000b99bf9a3b839b1ed0c2c9f780bdcd262aa9ad0062a5b6ebba58aaf9'
assert sha(a)==w['full_sha256']=='3cc2d9aed70f5527b7c910cd0bc477804adf0eb2fbaf513d067c80ef2090ff2a'
t=time.perf_counter()
p='critic_gsm_eval/gsm8k_test.jsonl'
assert sha(Path(p).read_bytes())=='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
D=docload(p);B,o=unpackbase(base);oo,R=unpackgrammar(grammar);assert oo==o
res=frozen_eval(D,ValueLM(B,o,R),l,a)
res.update(test_sha=sha(Path(p).read_bytes()),lex_sha=sha(l),full_sha=sha(a),base_sha=sha(base),grammar_sha=sha(grammar),base_and_grammar_bytes=len(base)+len(grammar),lex_module_bytes=len(l),full_module_bytes=len(a),seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
with open('critic_gsm_eval/vx_result.json','w') as f:json.dump(res,f,indent=2,sort_keys=True)
print(json.dumps(res,sort_keys=True))
