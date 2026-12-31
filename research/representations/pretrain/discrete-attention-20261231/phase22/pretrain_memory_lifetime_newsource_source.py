"""Gutenberg 11 official EPUB3, unmodified manifest spine XHTMLs in native document order."""
import urllib.request,zipfile,io,posixpath,hashlib,xml.etree.ElementTree as ET
def fetch():
 u='https://www.gutenberg.org/ebooks/11.epub3.images';req=urllib.request.Request(u,headers={'User-Agent':'Open research source reader'})
 with urllib.request.urlopen(req,timeout=35) as r:b=r.read();final=r.geturl()
 z=zipfile.ZipFile(io.BytesIO(b));root=ET.fromstring(z.read('META-INF/container.xml'));opf=next(x.attrib['full-path'] for x in root.iter() if x.tag.endswith('}rootfile'));f=ET.fromstring(z.read(opf));items={x.attrib['id']:x.attrib for x in f.iter() if x.tag.endswith('}item')}
 names=[]
 for x in f.iter():
  if x.tag.endswith('}itemref'):
   it=items[x.attrib['idref']]
   if it['media-type']=='application/xhtml+xml':names.append(posixpath.normpath(posixpath.join(posixpath.dirname(opf),it['href'])))
 D=[z.read(n) for n in names]
 return D,dict(url=u,resolved=final,zip_sha256=hashlib.sha256(b).hexdigest(),zip_bytes=len(b),spine=[[n,len(d),hashlib.sha256(d).hexdigest()] for n,d in zip(names,D)])
