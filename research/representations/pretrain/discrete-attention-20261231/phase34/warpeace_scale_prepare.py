from pathlib import Path
import sys,hashlib,json,struct
sys.path.insert(0,'/tmp/asta_jointcg.b4c1uA')
from joint_native import initbase
r=Path('warpeace_source.txt').read_bytes();a=r.index(b'\n',r.index(b'*** START OF'))+1;p=a+655360;N=1048576
base=r[p:p+N];mem=r[p+N:p+2*N];assert len(base)==len(mem)==N
pos=bytes(range(256))+bytes([255])*(N-256)
for k,v,z in [('base',base,pos),('memory',mem,pos),('combined',base+mem,pos*2)]:
 Path('warpeace_scale_'+k+'.raw').write_bytes(v);Path('warpeace_scale_'+k+'.pos').write_bytes(z);Path('warpeace_scale_'+k+'.weights').write_bytes(struct.pack('<Q',1)*len(v))
Path('warpeace_scale_base_init.bin').write_bytes(initbase([base]));Path('warpeace_scale_combined_init.bin').write_bytes(initbase([base,mem]))
print(json.dumps(dict(source_sha=hashlib.sha256(r).hexdigest(),base_sha=hashlib.sha256(base).hexdigest(),memory_sha=hashlib.sha256(mem).hexdigest(),base_bytes=N,memory_bytes=N,sealed_conditional_bytes=262144,body_offsets=[655360,1703936,2752512,3014656],scope='no conditional body extracted')))
