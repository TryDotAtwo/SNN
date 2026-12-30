"""Fit with --train; evaluate a frozen wire with --evaluate. Files read from a pinned official CPython checkout (v3.12.0/Doc/tutorial). No network or dataset discovery. Only published source bytes enter.
python raw_parametric_retrieval_run.py --train /path/to/cpython/Doc/tutorial > frozen.json
python raw_parametric_retrieval_run.py --evaluate /path/to/cpython/Doc/tutorial frozen.json
"""
import sys,json,base64,time,pathlib,hashlib
from record_fold import bgtrain
from record_fold_deploy import pack
from raw_orbit_pointer import selectmask
from raw_parametric_retrieval import fit
from raw_parametric_retrieval_eval import bgorder,score
C=[('introduction','0fc75c7d7532e28e9bfa8c37471df66b659c0e5d'),('controlflow','aa9caa101da40a43bee8581b75771689af1ca92a'),('datastructures','87614d082a1d4e0b76483577027fe747918b1e61'),('errors','1ec59767e9ce12918d286efeba1c73f0e4692b64')]
def readpart(root,entry):
 name,sha=entry;b=(root/(name+'.rst')).read_bytes()
 if hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=sha:raise ValueError('wrong content for '+name)
 return [s+b'\n\n' for s in b.split(b'\n\n')[:-1]]
def train_docs(root):
 a=[];n=0
 for c in C[:3]:
  for d in readpart(root,c):
   if n+len(d)>65400:return a
   a.append(d);n+=len(d)
 return a
if __name__=='__main__':
 job,root=sys.argv[1:3];root=pathlib.Path(root);ds=train_docs(root);bg=bgtrain(ds)
 if job=='--train':
  mask=selectmask(ds);freq,win,m,c=fit(ds,bg,mask)
  print(json.dumps(dict(format='WB2 gzip plus PS1 specialist (ABI in code)',bg_b64=base64.b64encode(pack(bg,b'')).decode(),wires={k:v[2].hex() for k,v in win.items()},selected=max(win,key=lambda x:win[x][0]),train_bytes=sum(map(len,ds)))))
 elif job=='--evaluate':
  cp=json.loads(pathlib.Path(sys.argv[3]).read_text());old=base64.b64decode(cp['bg_b64'])
  from record_fold_deploy import unpack
  bg,extra=unpack(old);assert extra is None
  ev=readpart(root,C[3]);x={k:bytes.fromhex(w) for k,w in cp['wires'].items()}
  print(json.dumps({'WB2':score(bg,2,x,ev),'WB4':score(bgorder(ds,4),4,x,ev)}))
 else:raise ValueError('choose --train or --evaluate')
