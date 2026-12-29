"""Frozen joint checkpoint and the original clocked SHD service with an edit tap."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request

from shd_build_study import install_host, generate, change, root, here

checkpoint='https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/796459f3240ad3d37673bfda6a54fe6153205c34/research/gpu-snn/speech-learning/rtx4090-420w-3db29c9/'


def fetch(out):
    out.mkdir(parents=True,exist_ok=True)
    # Reuse only the pinned test-set downloader and its integrity check.
    script=(here/'shd_fetch.py').read_text().split('\nwith concurrent.futures.ThreadPoolExecutor() as pool:')[0]
    context={}
    exec(compile(script,'shd_fetch.py','exec'),context)
    context['speech']('test')
    for name in ('joint-weights.f32le','clock-joint.csv'):
        f=out/name
        with urllib.request.urlopen(checkpoint+name,timeout=120) as resp, f.open('wb') as dest:
            shutil.copyfileobj(resp,dest)
        print('INPUT',name,hashlib.sha256(f.read_bytes()).hexdigest(),sep=',',flush=True)


def record(t,clock):
    src=clock/'region_inference_device.cuh'
    x=change(src.read_text(),
             'if (!lane) global_boxes[(tick & 1u)*region_graph::roi_count + first_roi + region]=my_mask[region];',
             '''if (!lane) {
                    static_assert(!count_mailboxes);
                    constexpr unsigned nr=region_graph::roi_count;
                    const unsigned id=first_roi+region;
                    const unsigned j=tick*nr+id;
                    unsigned word=my_mask[region];
                    global_boxes[2*nr+j]=word;
                    if (period>1 && unsigned(period-2)/2==j && tick>0) {
                        if (period&1) word=global_boxes[2*nr+j-nr];
                        else word&=word-1;
                    }
                    global_boxes[(tick&1u)*nr+id]=word;
                }''')
    src.write_text(x)
    src=t/'full_inference.cu'
    x='''#include <cstdint>
static int impact_code=1;
static uint32_t* impact_words=nullptr;
static int impact_size=0;
extern "C" void impact_arm(int code){ impact_code=code; }
'''+src.read_text()
    x=change(x,'    int poll = 1;', '''    int poll = impact_code;
    impact_words=boxes+2*shape::regions_count;
    impact_size=ticks*shape::regions_count;''')
    src.write_text(x+'''
extern "C" int impact_read(uint32_t* out,int n) {
    if(!impact_words||n!=impact_size)return -1;
    return cudaMemcpy(out,impact_words,n*sizeof(uint32_t),cudaMemcpyDeviceToHost);
}
''')


def build(out):
    out.mkdir(parents=True,exist_ok=True)
    cap=subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],
                                text=True).splitlines()[0].strip().replace('.','')
    env=dict(os.environ,SHD_CUDA_ARCH='sm_'+cap,SHD_INFERENCE_SCHEDULE='packed',SNN_OUTPUT_CLASSES='20')
    def run(*args):
        subprocess.run(list(map(str,args)),cwd=out,env=env,check=True)
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        for f in root.iterdir():
            if f.name!='training':(base/f.name).symlink_to(f)
        t=base/'training'/'shd'
        shutil.copytree(root/'training'/'shd',t)
        for f in (root/'training').iterdir():
            if f.name!='shd':(t.parent/f.name).symlink_to(f)
        install_host(t)
        cc=t/'shd_full_cuda.cu'
        cc.write_text(change(cc.read_text(),'boxes_{full_shd::native_mailbox_words()+ticks*shape::regions_count}',
                             'boxes_{full_shd::native_mailbox_words()+(ticks+2)*shape::regions_count}'))
        script=t/'build_full.sh'
        native=out/'async'
        run('bash',script,native,'beam-prepare')
        run('bash',script,native,'support')
        env['SHD_INFERENCE_LINK_BASE']=str(native)
        clock=out/'clock'
        clock.mkdir(exist_ok=True)
        for name in ('native_plan.o','native_relay.o','full_forward.o',
                     'region_training_device.cuh','region_inference_device.cuh'):
            shutil.copyfile(native/name,clock/name)
        generate(t,clock,'clock')
        record(t,clock)
        x=change(script.read_text(),'if [[ $'+'{2:-} == inference ]]; then\n    prepare_inference\n',
                 'if [[ $'+'{2:-} == inference ]]; then\n')
        script.write_text(x[:x.index('rustc --edition 2021 -O -D warnings --cfg shd_native_inference')])
        run('bash',script,clock,'inference')
        run('bash',script,clock)
    old=(here/'shd_service.cpp').read_text()
    service=old[:old.index('    if(timed)for(int k=0;k<32;k++)')]+(here/'impact_service.hpp').read_text()+old[old.index('} catch(const std::exception& ex)'):]
    (out/'service.cpp').write_text(service)
    run('h5c++','-O3','-std=c++17','-I'+str(here),out/'service.cpp','-ldl','-o',out/'service')


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[2] not in ('fetch','build'):
        raise SystemExit('impact_speech.py OUTPUT_DIRECTORY fetch|build')
    (fetch if sys.argv[2]=='fetch' else build)(Path(sys.argv[1]).resolve())
