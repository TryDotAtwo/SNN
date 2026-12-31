import urllib.request,hashlib
def source(phase,expected="2892e919000e17c83e1dac51b30f4675db50536b644d7579fe8a89bb399a9bdc",page=4096):
    u='https://www.gutenberg.org/cache/epub/35/pg35.txt'
    with urllib.request.urlopen(u,timeout=60) as r: raw=r.read()
    sha=hashlib.sha256(raw).hexdigest()
    if expected is not None and sha!=expected:raise ValueError('source changed; stop')
    n=len(raw);b=page*(n//(8*page))
    if b<page:raise ValueError('short corpus')
    i,j={'base':(1,3),'train':(3,5),'test':(5,7),'manifest':(0,0)}[phase]
    return raw[i*b:j*b],dict(url=u,sha=sha,bytes=n,unit=b,region=[i*b,j*b])
