"""Export fixed raw-hidden state ledger and certify proposed exact head edit."""
import sys,time,struct,hashlib,json
from pathlib import Path
import numpy as np
import qrnn as Q
def read():
 cp=Path(sys.argv[2]).read_bytes();raw=Path(sys.argv[3]).read_bytes();n=Q.Net(cp);x,y=Q.ids(raw,n.a);return cp,raw,n,x,y
def export():
 t=time.perf_counter();cp,raw,n,x,y=read()
 W,sw=n.q[-2];B,sb=n.q[-1];D,K=W.shape;assert D==n.h and K==n.K
 H=np.zeros((x.shape[1],D),np.int64);P=[];C=[]
 for xt,yt in zip(x,y):
  H,lo,_=n.step(H,xt,False);assert H.min()>=-7 and H.max()<=7
  P.append(H.astype('i1'));C.append(yt.astype('<u2'))
 H=np.concatenate(P);Y=np.concatenate(C);assert len(H)==len(raw)==len(Y)
 out=Path(sys.argv[4]);out.write_bytes(struct.pack('<4sIIIiii',b'QHE1',len(H),D,K,sw,sb,Q.SH)+W.astype('i1').tobytes()+B.astype('i1').tobytes()+H.tobytes()+Y.tobytes())
 print(json.dumps(dict(rows=len(H),hidden=D,classes=K,weight_scale=sw,bias_scale=sb,hidden_scale=Q.SH,cp_sha=hashlib.sha256(cp).hexdigest(),raw_sha=hashlib.sha256(raw).hexdigest(),bytes=out.stat().st_size,seconds=time.perf_counter()-t)))
def cert():
 t=time.perf_counter();cp,raw,n,x,y=read();r=json.loads(Path(sys.argv[4]).read_text());i,j,v=r['i'],r['j'],r['v'];new=[(a.copy(),s)for a,s in n.q];edits=r.get('edits',[[i,j,v]])
 assert len({j for i,j,v in edits})==len(edits)
 for i,j,v in edits:
  if i<n.h:new[-2][0][i,j]=v
  else:new[-1][0][j]=v
 c1=Q.pack(n.a,n.h,new);assert len(c1)==len(cp)
 before=Q.fullscore(n,x,y);after=Q.fullscore(Q.Net(c1),x,y);sign=Q.cmp(after,before)
 print(json.dumps(dict(edits=len(edits),i=i,j=j,v=v,old_loss=before.bits(),new_loss=after.bits(),gain_bits=before.bits()-after.bits(),exact_sign=sign,rank_prediction=r.get('majorizer_gain_bits',r['gain_bits']),wire=len(c1),seconds=time.perf_counter()-t,cp_sha=hashlib.sha256(c1).hexdigest(),base_sha=hashlib.sha256(cp).hexdigest(),exact_counts=dict(Q.COUNTS))))
 if sign>0:Path(sys.argv[5]).write_bytes(c1)
if __name__=='__main__':(export if sys.argv[1]=='export'else cert)()
