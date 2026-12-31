"""Author WASP v1.0 GeoQuery880 first full-size official fold. Only raw
English and FunQL strings, no other annotation. Test materialize after freeze.
"""
from pathlib import Path
from hashlib import sha256
import xml.etree.ElementTree as ET,tarfile,json,sys
A=Path('phase76_geo_source/wasp-1.0.tar.gz');ROOT='wasp-1.0/data/geo-funql/';FOLD=ROOT+'split-880/run-0/fold-0/'
def h(z):return sha256(z).hexdigest()
def main(k,out):
 assert k in ('train','test')
 if k=='test':assert Path('phase76_geo_frozen.json').exists() and json.load(open('phase76_geo_frozen.json'))['test_not_materialized']
 with tarfile.open(A)as t:
  I=tuple(map(int,t.extractfile(FOLD+('train-N792'if k=='train'else'test')).read().split()));R=ET.parse(t.extractfile(ROOT+'corpus.xml')).getroot();X={int(n.attrib['id']):n for n in R};assert len(X)==880 and len(set(I))==len(I)and all(i in X for i in I)
  if k=='test':assert not set(I)&set(map(int,t.extractfile(FOLD+'train-N792').read().split()))
 U=bytearray();O=[];D={};allp=0
 for i in I:
  row=X[i];q=row.find("nl[@lang='en']");y=row.find("mrl[@lang='geo-funql']");assert q is not None and y is not None
  x=' '.join(''.join(q.itertext()).split()).encode();v=' '.join(''.join(y.itertext()).split()).encode();assert x and v
  p=len(U);U+=x+b'\n'+v+b'\n\n';O.append((p,len(U)-p,p+len(x)+1));D.setdefault(x,set()).add(v)
 P=Path(out);assert not P.exists();P.write_bytes(U);J=dict(scope='WASP1.0 official GeoQuery880 first full-size fold '+k,raw_sha=h(U),bytes=len(U),records=len(I),distinct_inputs=len(D),ambiguous_inputs=sum(len(v)>1 for v in D.values()),distinct_pairs=sum(map(len,D.values())),archive_sha=h(A.read_bytes()),source_url='https://www.cs.utexas.edu/~ml/wasp/wasp-1.0.tar.gz',edition='GPLv2 author distribution; no source content republication',mask='split-880/run-0/fold-0/'+('train-N792'if k=='train'else'test'),normalization='XML English/FunQL text, whitespace single space')
 Path(out+'.meta.json').write_text(json.dumps(J,indent=2));print(J)
 if k=='test':Path(out+'.oracle.json').write_text(json.dumps(O))
if __name__=='__main__':main(*sys.argv[1:])
