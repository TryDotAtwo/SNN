"""Safe all-gate code-only exclusion on actual source; standard lossless
codecs tested for SAME visible grammar law. Never publish corpus/model bytes.
"""
from phase75_sync_inside import *
import json,zlib,bz2,lzma,time
from hashlib import sha256

def h(z):return sha256(z).hexdigest()
def main():
 B=Path('phase76_geo_ppm_copy.bin').read_bytes();D=json.load(open('phase76_geo_ppm_result.json'));assert h(B)==D['copy_sha'];r0=list(map(F,D['base']['raw_NLL']));gain=F(D['best']['paid_gain'][0])+8*(len(B)-D['base']['bytes']);upper=r0[1]-gain;R={}
 for k in ['known','anti','expanded','recursive']:
  z=tuple(sorted(bytes.fromhex(w)for w in json.load(open('phase76_geo_'+k+'_rules.json'))));M=WeightedModel(Model(B,b'\n',z,(1,1)),(1,)*len(z));w=M.wire();r={}
  for name,f,g in [('zlib',zlib.compress,zlib.decompress),('bz2',bz2.compress,bz2.decompress),('lzma',lzma.compress,lzma.decompress)]:
   t=time.perf_counter();q=f(w);u=time.perf_counter();assert g(q)==w;v=time.perf_counter();fee=8*(len(q)-len(B));r[name]=dict(payload_bytes=len(q),sha=h(q),payload_fee_lower_bits=fee,definitely_excluded=F(fee)>upper,compress_seconds=u-t,decompress_seconds=v-u)
  R[k]=dict(bytes=len(w),sha=h(w),actual_fee_bits=8*(len(w)-len(B)),safe_excluded=F(8*(len(w)-len(B)))>upper,standard_codecs=r)
 O=dict(scope='actual explicit/standard compressed same-law payload code alone exceeds maximum attainable source raw gain; no claim about all possible codes; no heldout',base_code_bytes=len(B),base_raw_NLL_upper_bits=float(upper),base_raw_NLL_upper_exact=str(upper),max_total_model_bytes=float(upper/8)+len(B),arms=R);Path('phase76_geo_code_fee_bound.json').write_text(json.dumps(O,indent=2));print('all excluded',all(m['safe_excluded']and all(r['definitely_excluded']for r in m['standard_codecs'].values())for m in R.values()),'upper',float(upper))
if __name__=='__main__':main()
