"""Ordinary codec storage menu, actual bytes and decode costs, no corpus input."""
from pathlib import Path
import zlib,lzma,time,json,argparse
p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args()
R={}
for path in sorted(Path(a.directory).glob('*.ngp')):
 if path.name.startswith('checkpoint-'):continue
 b=path.read_bytes();cases={'raw':{'bytes':len(b),'encode_s':0,'decode_s':0}}
 for name,C,D in [('zlib',zlib.compress,zlib.decompress),('lzma',lzma.compress,lzma.decompress)]:
  t=time.perf_counter();u=C(b);enc=time.perf_counter()-t;t=time.perf_counter();v=D(u);dec=time.perf_counter()-t
  assert v==b;cases[name]={'bytes':len(u),'encode_s':enc,'decode_s':dec}
 # Compression dispatch requires an explicit codec id (one byte) outside blobs.
 q=min(cases,key=lambda n:(cases[n]['bytes'],cases[n]['decode_s'],n))
 R[path.name]=dict(cases=cases,selected=q,packed_with_codec_byte=cases[q]['bytes']+1)
(Path(a.directory)/'storage.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
