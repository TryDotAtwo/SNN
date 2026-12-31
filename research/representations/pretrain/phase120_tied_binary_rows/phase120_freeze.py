from pathlib import Path
import json,hashlib,time
from phase96_tinystories_fetch import REV
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 a=json.load(open('phase120_tied_fit_result.json'));assert a['strict']['APR'] and a['strict']['HPX']
 prev=json.load(open('phase118_tinystories_valid_meta.json'));m=json.load(open('phase117_tinystories_train_meta.json'));assert a['source_sha']==m['sha'] and sha('phase117_tinystories_train.raw')==m['sha']
 arms={'FNG2':('FNG2','phase117_fixed.fng.bin'),'DGR1':('DGR1','phase117_dgr.bin'),'APR1':('APR1','phase118_prefix_candidate.bin'),'HPX1':('HPX1','phase119_hazard_candidate.bin'),'HBR1':('HBR1','phase120_tied_candidate.bin'),'WB1':('MKN','phase117_fixed.wb.bin')}
 models={k:{'kind':kind,'path':p,'bytes':Path(p).stat().st_size,'sha':sha(p)} for k,(kind,p) in arms.items()};assert models['HBR1']['sha']==a['candidate_sha']
 prior=json.load(open('phase118_validation_freeze.json'));paths=[v['path']for v in models.values()]+list(prior['files'])+['phase118_tinystories_valid_meta.json','phase118_validation_freeze.json','phase120_freeze.py','phase120_tinystories_next_fetch.py','phase120_validate_tied.py','phase120_tied_rows.py','grouped_binary_rows.py','phase120_tied_provider.cpp','phase120_tied_provider.py','phase120_tied_fit.py','phase120_tied_fit_result.json','phase120_tied_proposal_result.json','libtied_provider.so']
 x={'scope':'one prospective structural shared-row representation panel, source-only grouped model and all frozen physical controls, no previous validation reuse','revision':REV,'skip_retrieved_prefix_bytes':prev['retrieved_prefix_bytes'],'limit':prev['limit'],'source_raw':'phase117_tinystories_train.raw','source_meta':'phase117_tinystories_train_meta.json','source_sha':m['sha'],'source_bytes':m['bytes'],'score_seconds':prior['score_seconds'],'models':models,'files':{p:sha(p)for p in paths},'frozen_unix':time.time()}
 p=Path('phase120_validation_freeze.json');assert not p.exists() and not Path('phase120_tinystories_valid.raw').exists();p.write_text(json.dumps(x,indent=2));print('freeze',sha(p),x['skip_retrieved_prefix_bytes'],{k:v['bytes']for k,v in models.items()})
if __name__=='__main__':main()
