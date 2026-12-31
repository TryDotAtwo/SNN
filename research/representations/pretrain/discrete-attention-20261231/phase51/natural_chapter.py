"""Deterministic first chapter extraction from Gutenberg plain UTF-8."""
import pathlib,re,sys,hashlib,json
def chapter(path):
 data=pathlib.Path(path).read_bytes();s=data.decode('utf-8-sig').replace('\r\n','\n').replace('\r','\n')
 m=re.search(r'^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*?\*\*\*[ \t]*$',s,re.M)
 if not m:raise ValueError('Gutenberg body marker')
 a=s[m.end():]
 H=list(re.finditer(r'^[ \t]*(?:CHAPTER[ \t]+)?([IVXLCDM]+)\.(?:[ \t]+[^\n]*)?[ \t]*$',a,re.M))
 C=[(h.end(),j.start())for h,j in zip(H,H[1:])if h.group(1)=='I'and j.group(1)=='II']
 if not C:raise ValueError('first chapter headings unresolved')
 p,q=max(C,key=lambda z:(z[1]-z[0],-z[0]));b=a[p:q].strip().encode('utf-8')
 return b,dict(source_bytes=len(data),source_sha256=hashlib.sha256(data).hexdigest(),chapter_bytes=len(b),chapter_sha256=hashlib.sha256(b).hexdigest(),candidate_pairs=len(C))
if __name__=='__main__':
 b,r=chapter(sys.argv[1]);pathlib.Path(sys.argv[2]).write_bytes(b);print(json.dumps(r))
