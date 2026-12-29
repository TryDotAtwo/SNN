"""Follow-up after shd_study.sh. Fit a deterministic mask on the train split.
Only downstream comparisons read the test split. No new support objects.
"""
import os
from pathlib import Path
import csv,subprocess,sys,shutil,tempfile
from shd_build_study import here,root,change,clocked_header

work=Path(sys.argv[1]).resolve()
b=work/'build'
base=b/'async'
variant=b/'silent'
variant.mkdir(exist_ok=True)
env=dict(os.environ,SHD_CUDA_ARCH='sm_86',SHD_INFERENCE_SCHEDULE='packed',
         SNN_OUTPUT_CLASSES='20',SNN_RETAIN='31',SHD_INFERENCE_LINK_BASE=str(base))

def run(*args,**options):
    subprocess.run(list(map(str,args)),cwd=work,env=env,check=True,**options)

run('h5c++','-O3','-std=c++17',here/'shd_service.cpp','-ldl','-o',b/'probe')
if not (work/'mask.cells').exists():
    run(b/'probe','train-scan',b/'census/libshd_cuda.so','native.f32le','shd_train.h5',
        'TRAIN','mask','clock-train.x')
support=(work/'mask.cells').read_bytes()
assert len(support)==1059840
print('FITTED',sum(x>0 for x in support),len(support),sep=',',flush=True)

with tempfile.TemporaryDirectory() as td:
    build_root=Path(td)
    for f in root.iterdir():
        if f.name!='training':(build_root/f.name).symlink_to(f)
    t=build_root/'training'/'shd'
    shutil.copytree(root/'training'/'shd',t)
    for f in (root/'training').iterdir():
        if f.name!='shd':(t.parent/f.name).symlink_to(f)
    script=t/'build_full.sh'
    x=change(script.read_text(),'if [[ $'+'{2:-} == inference ]]; then\n    prepare_inference\n',
             'if [[ $'+'{2:-} == inference ]]; then\n')
    script.write_text(x[:x.index('rustc --edition 2021 -O -D warnings --cfg shd_native_inference')])
    for name in ('native_plan.o','native_relay.o','full_forward.o','region_training_device.cuh',
                 'region_inference_device.cuh'):
        shutil.copyfile(base/name,variant/name)
    header=variant/'region_inference_device.cuh'
    clocked_header(header)
    x=(here/'shd_mask.cuh').read_text()+'\n'+header.read_text()
    site='const unsigned fired = __hge2_mask(v, cuda_cutoff);'
    x=change(x,site,site[:-1]+' & kept(warp,shd::full::tensor_cells/2+32*g,lane);')
    x=change(x,'const unsigned mask = RegionalDynamics ? __hge2_mask(v, tile_threshold) : 0;',
             'const unsigned mask = RegionalDynamics ? (__hge2_mask(v, tile_threshold) & kept(warp,tile*64+p*32,lane)) : 0;')
    header.write_text(x)
    run('bash',script,variant,'inference')
    run('bash',script,variant)
env['STUDY_FULL_COUNTS']=str(work/'clock-test.counts')
run(b/'probe','trim',variant/'libshd_cuda.so','native.f32le','shd_test.h5','TEST','trim','mask.cells')

def samples(name):
    with (work/name).open() as f:return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
a=samples('clock-test.csv')
c=samples('trim.csv')
assert len(a)==len(c)==2264 and all(x['y']==y['y'] and x['i']==y['i'] for x,y in zip(a,c))
print('SILENCE',sum(x['pred']==x['y'] for x in a),sum(x['pred']==x['y'] for x in c),
      sum(x['pred']!=y['pred'] for x,y in zip(a,c)),sum(x['changed_bins']>0 for x in c),
      sum(x['changed_bins'] for x in c),sum(x['l1'] for x in c),sep=',')
held=(work/'census.cells').read_bytes()
for name,offset,size,group in [('tensor',0,1536,128),('cuda',1536,384,32),('cuda_pair',1536,384,64)]:
    train=[support[w*1920+j:w*1920+j+group] for w in range(552) for j in range(offset,offset+size,group)]
    test=[held[w*1920+j:w*1920+j+group] for w in range(552) for j in range(offset,offset+size,group)]
    print('UNITS',name,group,len(train),sum(sum(v!=0 for v in t) for t in train),
          sum(not any(t) for t in train),sum(not any(t) and any(u) for t,u in zip(train,test)),
          sum(not i and bool(j) for t,u in zip(train,test) for i,j in zip(t,u)),sep=',')
