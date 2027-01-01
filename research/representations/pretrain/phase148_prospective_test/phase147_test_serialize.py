"""Pinned WikiText-2 raw-v1 serializer v2, TEST-only entry.
Same stored text strings/UTF-8/top heading regex as phase123 serializer.
Called by the prospective frozen TEST admission driver; no model access.
"""
from pathlib import Path
import re,hashlib
from time import monotonic
TOP=re.compile(r'^ = [^=\n]+ = \n$')
REPO="Salesforce/wikitext"
REV="b08601e04326c79dfdd32d625aee71d232d685c3"
def sha(b):return hashlib.sha256(b).hexdigest()
def serialize_test(path,freeze_sha,parquet_sha,parquet_bytes):
    import pyarrow.parquet as pq
    t=monotonic();path=Path(path)
    if not re.fullmatch(r"[0-9a-f]{64}",freeze_sha):raise ValueError("actual pre-acquisition TEST freeze")
    with path.open("rb") as f:
        if path.stat().st_size!=parquet_bytes or hashlib.file_digest(f,"sha256").hexdigest()!=parquet_sha:raise ValueError("actual pinned fetched parquet identity")
    table=pq.read_table(path,columns=["text"]);rows=table.column("text").to_pylist()
    B=bytearray();O=[0];heads=empty=pre=0
    for s in rows:
        if not isinstance(s,str):raise ValueError("actual stored text row")
        if not s:empty+=1
        if TOP.fullmatch(s):
            if len(B)>O[-1]:O.append(len(B))
            heads+=1
        elif heads==0:pre+=len(s.encode("utf-8"))
        B.extend(s.encode("utf-8"))
    if len(B)>O[-1]:O.append(len(B))
    if pre or not heads or len(O)-1!=heads:raise ValueError("unmapped nonempty preamble or empty heading document")
    h=sha(B)
    M=dict(scope="pinned official stored WikiText-2 raw-v1 strings UTF-8 concatenated exactly; zero-byte rows add nothing; same phase123 heading-defined resets",
      repo=REPO,revision=REV,split="test",parquet_bytes=parquet_bytes,parquet_sha256=parquet_sha,stored_rows=len(rows),
      zero_byte_rows=empty,heading_defined_docs=heads,bytes=len(B),docs=len(O)-1,offsets=O,sha=h,sha256=h,
      document_sha256=[sha(memoryview(B)[a:b])for a,b in zip(O,O[1:])],
      model_freeze_sha=freeze_sha,freeze_sha256=freeze_sha,seconds=monotonic()-t)
    return B,M

