"""Train on public Python tutorial, preserving earlier literal suffix source and true document boundaries.
python pretrain_pushdown_joint_natural.py train CPYTHON/Doc/tutorial pretrain_raw_parametric_retrieval_frozen.json
python pretrain_pushdown_joint_natural.py evaluate CPYTHON/Doc/tutorial pretrain_raw_parametric_retrieval_frozen.json pretrain_pushdown_joint_natural_train.json
For deployed portable checkpoint, use pretrain_pushdown_deploy.load(base64.b64decode(...)), then Decoder(*result).
"""
import base64,json,sys,pathlib
from pretrain_raw_parametric_retrieval_run import train_docs,readpart
from pretrain_raw_parametric_retrieval_eval import bgorder
from pretrain_pushdown_joint import fit,test
if __name__=='__main__':
 op,folder,old,*more=sys.argv[1:];root=pathlib.Path(folder);d=train_docs(root);bg=bgorder(d,4)
 suffix=bytes.fromhex(json.loads(pathlib.Path(old).read_text())['wires']['literal'])
 if op=='train':out=fit(d,bg,4,suffix,prequential=True)
 elif op=='evaluate':
  frozen=json.loads(pathlib.Path(more[0]).read_text());w={k:bytes.fromhex(v) for k,v in frozen['wires'].items()};w['off']=b''
  ev=readpart(root,('classes','7b92e1a51b6e677f517551c81992348f6b7008fc'));out=test(ev,bg,4,suffix,w)
 else:raise ValueError('expected train or evaluate')
 print(json.dumps(out))
