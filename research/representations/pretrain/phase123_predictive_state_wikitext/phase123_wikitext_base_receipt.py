"""Exact frozen source score for actual WikiText serialization, no unseen data."""
from pathlib import Path
import hashlib,json,time,resource
from frozen_context_native import NativeFrozen
t=time.monotonic();m=json.load(open('phase123_wikitext_train_meta.json'));raw=Path('phase123_wikitext_train.raw').read_bytes();cp=Path('phase123_wikitext_smoothed_selected.bin').read_bytes()
assert hashlib.sha256(raw).hexdigest()==m['sha'];T=(2*len(raw)).bit_length();cap=4175609856
B=NativeFrozen('./libfrozen_context_native.so',cp,cap,1200)
R=B.score(raw,1200,T,offsets=m['offsets'],memory=cap)
z={'scope':'actual exact directed frozen FNG source score, no unseen data','source_sha':m['sha'],'source_bytes':len(raw),'docs':m['docs'],'base_sha':hashlib.sha256(cp).hexdigest(),'base_bytes':len(cp),'ticks':T,'native':R.stats,'raw_ticks':R.stats['raw_ticks'],'raw_bits_interval':[v/(1<<T)for v in R.stats['raw_ticks']],'seconds':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'prior_score_receipt_not_captured':True}
Path('phase123_wikitext_base_receipt.json').write_text(json.dumps(z,indent=2));print({k:z[k]for k in ('raw_bits_interval','seconds','base_bytes')})
