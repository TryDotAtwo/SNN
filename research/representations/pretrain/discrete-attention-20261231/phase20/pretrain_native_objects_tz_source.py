"""Only the pinned public-domain IANA tzdb release. TRAIN defaults; heldout separate explicit call."""
import urllib.request,hashlib
BASE='https://data.iana.org/time-zones/tzdb-2024a/'
TRAIN=('africa','antarctica','asia','australasia','europe','northamerica')
TEST=('southamerica',)
def fetch(names=TRAIN):
 out=[];meta=[]
 for name in names:
  if name not in TRAIN+TEST:raise ValueError('not in prereg')
  req=urllib.request.Request(BASE+name,headers={'User-Agent':'Research data reader'})
  with urllib.request.urlopen(req,timeout=30) as f:d=f.read()
  if not d or d.startswith(b'<!DOCTYPE'):raise ValueError('source not available')
  out.append(d);meta.append([name,len(d),hashlib.sha256(d).hexdigest()])
 return out,meta
