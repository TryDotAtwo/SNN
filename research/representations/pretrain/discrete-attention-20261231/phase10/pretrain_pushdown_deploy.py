"""Single PSB2 checkpoint, optional greedy-only path and structural certificate.
For trusted project-generated files. BG spec 0: compact counted rows; 1: reconstruct from framed raw public synthetic training documents. Wire bytes do not include this shared executable ABI. A cold rebuild is NOT free. No handwritten grammar enters training or decoding.
"""
import gzip,struct,math,time
from pretrain_pushdown_joint import Head,un
from pretrain_pushdown_raw import RawBase
from record_fold_deploy import pack,unpack
from pretrain_raw_parametric_retrieval_eval import bgorder
def full_pack(head,bg,K,suffix,docs=None):
 if not 1<=K<=255 or len(head)>65535 or len(suffix)>65535:raise ValueError('scope')
 atomic=struct.pack('>H',len(suffix))+suffix+pack(bg,b'');method=0;data=atomic
 if docs is not None:
  alt=gzip.compress(b''.join(struct.pack('>I',len(d))+d for d in docs),mtime=0)
  if len(alt)+2+len(suffix)<len(data):method=1;data=struct.pack('>H',len(suffix))+suffix+alt
 return b'PSB2'+bytes([method,K])+struct.pack('>H',len(head))+head+data
def load(buf):
 if buf[:4]!=b'PSB2' or len(buf)<8:raise ValueError('header')
 meth,K=buf[4:6];n=int.from_bytes(buf[6:8],'big')
 if not K:raise ValueError('context')
 head=buf[8:8+n];h=Head(head);blob=buf[8+n:]
 if meth==0:
  size=int.from_bytes(blob[:2],'big');suffix=blob[2:2+size];bg,w=unpack(blob[2+size:]);assert w is None
 elif meth==1:
  size=int.from_bytes(blob[:2],'big');suffix=blob[2:2+size];raw=gzip.decompress(blob[2+size:]);docs=[];p=0
  while p<len(raw):
   if p+4>len(raw):raise ValueError('truncated document')
   m=int.from_bytes(raw[p:p+4],'big');p+=4
   if p+m>len(raw):raise ValueError('truncated payload')
   docs.append(raw[p:p+m]);p+=m
  bg=bgorder(docs,K)
 else:raise ValueError('method')
 return head,bg,K,suffix
class Decoder:
 def __init__(self,head,bg,K,suffix):
  self.h=Head(head);self.b=RawBase(bg,K,suffix)
 def vec(self):
  b=self.b.ordinary();return self.h.vec(self.b.vec(b))
 def observe(self,x):
  b=self.b.ordinary();p=self.b.C.logp(x,math.log(b[x]));t,r=self.h.decision()
  q=(1-r)*math.exp(p)+(r if x==t else 0.)
  self.b.observe(x,b);self.h.observe(x);return math.log(q)
def forced(h):
 t,r=h.decision();return t if t>=0 and r>.5 else None
def inverse_language_certificate(w):
 """Parses actual SP2 weights, not target grammar: any word of learned push symbols followed by ANY byte outside all roles admits forced cyclically reverse-typed returns then fixed terminal. Nonempty prefix only."""
 ps,mode,R=un(w);A=dict(ps)
 if not A or mode!='stack':return None
 for z in (0,4):
  if z not in R or R[z][0]!=-1 or R[z][1]<=128:return None
 if 5 not in R or R[5][0]<0 or R[5][1]<=128:return None
 ret=[b for _,b in ps];term=R[5][0]
 return dict(pushes=list(A.items()),nonrole_trigger_count=256-2*len(ps),terminal=term,min_probability=min(R[z][1] for z in (0,4,5))/256.,terminal_outside_roles=term not in set(A)|set(ret))
def greedy_only(w,raw,stop,limit):
 """Cold standalone native path. If uncertified, return partial prefix and False rather than guessing, then caller uses full model+replays actual prefix and decisions. No tokens read from dataset after raw."""
 h=Head(w)
 for x in raw:h.observe(x)
 out=bytearray()
 for _ in range(limit):
  x=forced(h)
  if x is None:return bytes(out),False
  out.append(x);h.observe(x)
  if x==stop:return bytes(out),True
 return bytes(out),False
