import sys,re,hashlib,json
from pathlib import Path
raw=sys.stdin.buffer.read();lines=raw.splitlines(keepends=True);p=0;start=end=None
for line in lines:
 if re.match(br'^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK',line,re.I):
  if start is not None:raise ValueError('multiple start markers')
  start=p+len(line)
 if re.match(br'^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK',line,re.I):
  if end is not None:raise ValueError('multiple end markers')
  end=p
 p+=len(line)
assert start is not None and end is not None and start<end
assert len(raw)==890348, "official edition length changed"
body=raw[start:end];mid=len(body)//2;fit=body[:mid]
Path('pg345_fit.raw').write_bytes(fit)
z=dict(url='https://www.gutenberg.org/cache/epub/345/pg345.txt',source_bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest(),body_start=start,body_end=end,body_bytes=len(body),midpoint=mid,fit_bytes=len(fit),fit_sha256=hashlib.sha256(fit).hexdigest(),scope='FIT only written; heldout bytes discarded, no scoring')
Path('pg345_fit_metadata.json').write_text(json.dumps(z,indent=2))
print(json.dumps(z))
