"""Reconstitute already-scored same winning role controls from retained
TRAIN ONLY, no new role/head selection, exact wire length match."""
from raw_graph_role_deploy import RawGraph
from raw_graph_role_fit import describe,build_controls
from raw_lexical_odds import read_frames
from raw_record_schema import field
from binary_composition_learning import Model
from pathlib import Path
from time import perf_counter
import hashlib,json,sys
def main():
 inp='graphlog_rule11_raw_inputs.jsonl';ans='graphlog_rule11_raw_answers.jsonl';assert hashlib.sha256(Path(inp).read_bytes()).hexdigest()=='e3165fab61cb349f0d5371d557a8282dc12f959b27e208a34c17eb01179bcf61' and hashlib.sha256(Path(ans).read_bytes()).hexdigest()=='0d544db620e36cb5783c6c320ae5347b9265e56f474accea160c59d172392281'
 t=perf_counter();I,Y=read_frames(inp,ans);P=Path('graphlog_rule11_raw_model_composition.bin');G=RawGraph(P.read_bytes());R=G.role;Z=[(R.S.split(x['source']),R.Q.split(x['query']))for x in I]
 S,D,H,A,dep=describe(R,Z,Y,float('inf'));assert S==G.S
 L,B,_,_=build_controls(S,A,Y);base=Model(S,G.M.base,{})
 R0=json.load(open('graphlog_rule11_raw_model.json'))['completed'][0];expected={x['name']:x['bytes']for x in R0['controls']}
 models={}
 for name,M in [('role_lookup',L),('role_bag',B),('rowless',base)]:
  cp=b'RGC1'+field(R.pack())+field(G.off)+field(M.wire())
  if name.startswith('role_'):assert len(cp)==expected[name[5:]]
  p=Path('graphlog_rule11_frozen_'+name+'.bin');p.write_bytes(cp);assert RawGraph(cp).role.pack()==R.pack();models[name]=dict(path=str(p),bytes=len(cp),sha=hashlib.sha256(cp).hexdigest())
 Path('graphlog_rule11_reconstituted_controls.json').write_text(json.dumps(dict(scope='same already-scored role controls only, no TEST',models=models,seconds=perf_counter()-t),indent=2));print(models)
if __name__=='__main__':main()
