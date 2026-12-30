"""Fit / evaluate frozen native programs from locally provided official public sources.
Earlier standalone parametric-retrieval fallback must have been obtained on TRAIN only.
Usage: python joint_raw_program_tree_run.py train|eval CPython/Doc/tutorial raw_parametric_retrieval_frozen.json [joint_raw_program_tree_frozen.json]
"""
import sys,pathlib,json,base64,time
from raw_parametric_retrieval_run import train_docs,readpart
from raw_parametric_retrieval_eval import bgorder
from record_fold_deploy import unpack
from joint_raw_program_tree import observations,Trainer
from joint_raw_program_tree_eval import evaluate
def fit_all(raw,bg,B):
 E=observations(raw,bg,B);ans={}
 for key,m,ref in [('joint',(3,4,5),True),('literal',(3,4,5),False),('literal_input',(3,),True),('literal_both',(3,),False)]:
  tr=Trainer(E,m,ref);net,g,w=tr.opt(tuple(range(len(E))),0);ans[key]=dict(net=net,gain=g,wire=base64.b64encode(w).decode(),native_bytes=len(w),blocked=tr.blocked,used=tr.used,budget=tr.cap)
 return ans
if __name__=='__main__':
 job,root,cpp=sys.argv[1:4];root=pathlib.Path(root);cp=json.loads(pathlib.Path(cpp).read_text());D=train_docs(root)
 bg,_=unpack(base64.b64decode(cp['bg_b64']));B=bytes.fromhex(cp['wires']['literal'])
 if job=='train':print(json.dumps(fit_all(D,bg,B)))
 elif job=='eval':
  ws={k:base64.b64decode(v['wire']) for k,v in json.loads(pathlib.Path(sys.argv[4]).read_text()).items()}
  test=readpart(root,('modules','bf9e8e0b7b806657ffdae7a5b9e47dc5b9a11ebd'))
  print(json.dumps({'WB2':evaluate(test,bg,2,B,ws),'WB4':evaluate(test,bgorder(D,4),4,B,ws)}))
 else:raise ValueError('train or eval')
