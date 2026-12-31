"""Prospective decTest publisher archive manifest + TRAIN-only extraction.
No reserved file is decompressed/read, no arithmetic operation or answer parser.
Caller operates in authorized project scratch, never runs on test archive bodies.
"""
from urllib.request import urlopen,Request
from urllib.parse import urlparse
from zipfile import ZipFile
from io import BytesIO
from pathlib import Path,PurePosixPath
from hashlib import sha256
import gzip,json,base64,time,sys
URL="https://speleotrove.com/decimal/dectest.zip"
VERSION="2.62 (publisher date 2010-04-19)"
PRIMARY={"randoms.dectest","randombound32.dectest"}
WRAPPERS={"testall.dectest","decsingle.dectest","decdouble.dectest","decquad.dectest"}
def group(name):
 b=PurePosixPath(name).name.lower()
 if b in PRIMARY:return "RESERVE_primary"
 if b in WRAPPERS:return "EXCLUDE_wrapper"
 if not b.endswith(".dectest"):return "EXCLUDE_nonrecord"
 if b.startswith(("ds","dd","dq")):return "RESERVE_format"
 return "TRAIN"
def main(root):
 t=time.perf_counter()
 req=Request(URL,headers={"User-Agent":"Research corpus reproducibility (metadata and authorized training files)"})
 with urlopen(req,timeout=45) as r:w=r.read();resolved=r.geturl()
 # Source may redirect only to official publisher host.
 assert urlparse(resolved).scheme=="https" and urlparse(resolved).hostname in ("speleotrove.com","www.speleotrove.com"),resolved
 z=ZipFile(BytesIO(w));infos=sorted((x for x in z.infolist() if not x.is_dir()),key=lambda x:x.filename)
 keys=[PurePosixPath(x.filename).name.lower()for x in infos];assert len(keys)==len(set(keys))
 assert PRIMARY<=set(keys),"mandatory reserve group absent"
 manifest=[dict(member=x.filename,bytes=x.file_size,compressed=x.compress_size,crc32=format(x.CRC,"08x"),partition=group(x.filename))for x in infos]
 # Exact partition fixed by predeclared names, before any file body opened.
 root=Path(root);root.mkdir(parents=True,exist_ok=False)
 train=root/"train";train.mkdir()
 H=sha256();rows=[];docs=[]
 for x,m in zip(infos,manifest):
  if m["partition"]!="TRAIN":continue
  d=z.read(x);assert len(d)==m["bytes"]
  m["sha256"]=sha256(d).hexdigest();m["neutral_file"]=f"{len(rows):04d}.raw"
  (train/m["neutral_file"]).write_bytes(d)
  H.update(len(d).to_bytes(8,"little"));H.update(d)
  rows.append(m);docs.append(base64.b64encode(d).decode("ascii"))
 with gzip.open(root/"train_docs.json.gz","wt",encoding="utf8") as f:json.dump({"docs_base64":docs},f,separators=(",",":"))
 # Do not save full archive or any reserved decompressed bytes.
 m=dict(source=URL,resolved=resolved,version=VERSION,archive_bytes=len(w),archive_sha256=sha256(w).hexdigest(),
  license="https://speleotrove.com/decimal/ICU-license.html (publisher explicitly states testcase files are covered)",
  manifest=manifest,train_docs=len(rows),train_bytes=sum(x["bytes"]for x in rows),train_framed_sha256=H.hexdigest(),
  guarantee="only TRAIN z.read calls; reserve member names/CRC/length metadata only; no reserved byte body, no model parser/fit",elapsed_s=time.perf_counter()-t)
 (root/"manifest.json").write_text(json.dumps(m,indent=2))
 totals={}
 for x in manifest:
  a=totals.setdefault(x["partition"],[0,0]);a[0]+=1;a[1]+=x["bytes"]
 print(json.dumps(dict(archive_sha=m["archive_sha256"],archive_bytes=m["archive_bytes"],train_docs=m["train_docs"],train_bytes=m["train_bytes"],
  train_framed_sha=m["train_framed_sha256"],partition=totals,train_members=[x["member"]for x in rows],reserve_primary=[x["member"]for x in manifest if x["partition"]=="RESERVE_primary"],seconds=m["elapsed_s"])))
if __name__=="__main__":main(sys.argv[1])
