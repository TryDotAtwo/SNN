"""Data-only adapter from official SCAN task file + MCD1 split. Learner
consumes exclusively emitted raw train tape; no action names, alignments,
IDs or target grammar. Test extraction is separate, after freeze only.
"""
from pathlib import Path
from hashlib import sha256
import tarfile,json,sys
D=Path('phase75_scan_source');ALL=D/'tasks.all';S=D/'splits.tar.gz'
def h(z):return sha256(z).hexdigest()
def split(name,output):
 assert name in ('train','test')
 if name=='test':assert Path('phase75_scan_frozen.json').exists() and json.load(open('phase75_scan_frozen.json'))['test_not_materialized']
 with tarfile.open(S)as t:J=json.load(t.extractfile('scan-splits/mcd1.json'))
 A=ALL.read_bytes();R=A.splitlines();I=J[name+'Idxs'];assert len(set(I))==len(I)and all(0<=i<len(R)for i in I)
 if name=='test':assert not set(I)&set(J['trainIdxs'])
 U=bytearray();O=[];L=[]
 for j in I:
  row=R[j];assert row.startswith(b'IN: ') and row.count(b' OUT: ')==1
  q,y=row[4:].split(b' OUT: ');q=q.strip();y=y.strip();assert q and y and b'\n'not in q+y
  i=len(U);U+=q+b'\n'+y+b'\n\n';O.append((i,len(U)-i,i+len(q)+1));L.append((len(q),len(y)))
 p=Path(output);assert not p.exists();p.write_bytes(U)
 M=dict(scope='official SCAN MCD1 '+name+' only',raw_sha=h(U),bytes=len(U),records=len(I),min_input=min(a for a,b in L),max_input=max(a for a,b in L),max_output=max(b for a,b in L),official_tasks_sha=h(A),official_splits_sha=h(S.read_bytes()),source_url='https://raw.githubusercontent.com/brendenlake/SCAN/master/tasks.txt',split_url='https://storage.googleapis.com/cfq_dataset/scan-splits.tar.gz',index_convention='zero-based official JSON indices')
 Path(output+'.meta.json').write_text(json.dumps(M,indent=2))
 if name=='test':Path(output+'.oracle.json').write_text(json.dumps(O))
 print(M)
if __name__=='__main__':split(*sys.argv[1:])
