"""Public real play-by-play episodic raw bytes, not sports labels. Official schema's game-ID boundary is used ONLY to segment document resets and select a study panel, not passed to any model feature/target specification. Trainer sees raw full records. 2023 reserved for independent prospective evaluation after model freeze."""
import urllib.request,zipfile,io,hashlib,collections
def digest(x):return hashlib.sha256(x).hexdigest()
def get(year,expected=None):
 u='https://www.retrosheet.org/events/'+str(year)+'eve.zip';bundle=urllib.request.urlopen(u,timeout=30).read()
 f=zipfile.ZipFile(io.BytesIO(bundle));sha=digest(bundle)
 if expected is not None and sha!=expected:raise ValueError('source version changed')
 ds=[];meta=[];pre=0
 for member in sorted(n for n in f.namelist() if n.upper().endswith(('.EVA','.EVN'))):
  rows=f.read(member).splitlines(keepends=True);games=[];g=None
  for row in rows:
   if row.startswith(b'id,'):
    if g is not None:games.append((ident,b''.join(g)))
    ident=row.rstrip(b'\r\n')[3:];g=[]
   if g is None:pre+=len(row)
   else:g.append(row)
  if g is not None:games.append((ident,b''.join(g)))
  if games:
   gid,d=min(games,key=lambda item:(hashlib.sha256(item[0]).digest(),item[0]))
   ds.append(d);meta.append([member,len(games),gid.decode('ascii'),len(d),digest(d)])
 if not ds:raise ValueError('no eligible regular-season event files')
 return ds,dict(year=year,url=u,zip_sha=sha,zip_bytes=len(bundle),files=len(ds),season_games=sum(z[1] for z in meta),selected_games=len(ds),selected_bytes=sum(map(len,ds)),skipped_other_preamble_byte_count=pre,selected=meta)
def infer_sep(docs):
 candidates=None;rows=0
 for d in docs:
  for row in d.split(b'\n'):
   row=row.removesuffix(b'\r')
   if not row:continue
   s=set(row)
   candidates=s if candidates is None else candidates&s;rows+=1
 # No search over hand-picked punctuation. Exact necessary condition of the
 # declared file class: every nonempty record has an explicit separator.
 if not candidates or len(candidates)!=1:raise ValueError('raw data do not determine a unique column-separator candidate: '+repr(candidates))
 return next(iter(candidates)),rows
