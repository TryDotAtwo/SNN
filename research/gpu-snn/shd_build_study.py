"""Derive interventions from one immutable SHD build in a separate work directory.

Run on a study host. No checkout files are overwritten. All entry points
added to the DSOs are for a single sequential evaluation handle.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from shd_interventions import patch, change, clocked_header

here = Path(__file__).resolve().parent
root = here.parents[1]


def install_host(t):
    p = t/'shd_full_cuda.cu'
    s = p.read_text()
    s = change(s, 'struct Totals {', '''static unsigned answer_out;
static uint8_t* study_frame_ptr;
static float* study_features_ptr;
static uint32_t* study_counts_ptr;
struct Totals {
    unsigned answer;''')
    s = change(s, '__device__ void classify(const float* logits', '__device__ int classify(const float* logits')
    s = change(s, '}\n\n__global__ void loss(const float* logits, const float* biases,',
               '    return predicted;\n}\n\n__global__ void loss(const float* logits, const float* biases,')
    s = change(s, '    classify<true>(logits, biases, labels[sample]',
               '    totals->answer=classify<true>(logits, biases, labels[sample]')
    s = change(s, '        totals_.download(&totals, 1);','''        totals_.download(&totals, 1);
        answer_out=totals.answer;
        study_features_ptr=features_.get();
        study_counts_ptr=inference_counts_.get();''')
    s = change(s, '        data_[split].samples = count;', '''        data_[split].samples = count;
        study_frame_ptr=data_[split].frames.get();''')
    # The packet tape is accessed past the prefix cleared by the public launcher.
    s = change(s, 'boxes_{full_shd::native_mailbox_words()}',
               'boxes_{full_shd::native_mailbox_words()+ticks*shape::regions_count}')
    source = 'CUDA_CHECK(full_shd::encode_transport(transport_regions_.get(), transport_edges_.get(), weights_.get() + edge_offset(), plan_.get()));'
    s = change(s,source,source+'\n'+patch+'''
        study_weights_ptr=effective_weights_.get();
        study_dyn=dynamics();
        study_inputs_ptr=weights_.get()+input_offset();
        study_head_ptr=weights_.get()+shape::parameters;''')
    s = change(s,'template<class T> class Device {',
               (here/'shd_graph.hpp').read_text()+'\ntemplate<class T> class Device {')
    p.write_text(s+r'''
extern "C" int study_answer(){return int(answer_out);}
extern "C" int study_feed(const uint8_t* x){
    return cudaMemcpy(study_frame_ptr,x,ticks*bands,cudaMemcpyHostToDevice);
}
extern "C" int study_width(){return readout_width;}
extern "C" int study_offset(){return shape::parameters;}
extern "C" void study_graph(const unsigned char* activity){export_active_graph(activity);}
extern "C" int study_regions(){return shape::regions_count;}
extern "C" int study_features(float* out){
    return cudaMemcpy(out,study_features_ptr,readout_width*sizeof(float),cudaMemcpyDeviceToHost);
}
extern "C" int study_counts(uint32_t* out){
    return cudaMemcpy(out,study_counts_ptr,readout_width*sizeof(uint32_t),cudaMemcpyDeviceToHost);
}
''')
    p=t/'fits_cuda.cu'
    s=change(p.read_text(),'struct Totals {','''static unsigned answer_out;
static uint8_t* study_frame_ptr;
struct Totals {
    unsigned answer;''')
    s=change(s,'    totals->correct += unsigned(prediction == sample_label);',
             '    totals->answer=prediction;\n    totals->correct += unsigned(prediction == sample_label);')
    s=change(s,'        if (totals.bad) throw','        answer_out=totals.answer;\n        if (totals.bad) throw')
    s=change(s,'        dst.samples = count;', '        dst.samples = count;\n        study_frame_ptr=dst.frames.pointer;')
    p.write_text(s+r'''
extern "C" int study_answer(){return int(answer_out);}
extern "C" int study_feed(const uint8_t* x){
    return cudaMemcpy(study_frame_ptr,x,ticks*inputs,cudaMemcpyHostToDevice);
}
''')


def generate(t, build, mode):
    header = build/'region_inference_device.cuh'
    if mode != 'async':
        clocked_header(header)
    if mode == 'census':
        x=(here/'shd_census.cuh').read_text()+'\n'+header.read_text()
        x=change(x,'region_spikes[region] += fired & 0x00010001u;',
                 '''study_seen(tick,warp,shd::full::tensor_cells/2+32*g,lane,fired);
            region_spikes[region] += fired & 0x00010001u;''')
        site='spikes[tile].b[p] = pack_half2(fired);'
        x=change(x,site,site+'\n                    study_seen(tick,warp,tile*64+p*32,lane,pack_half2(fired)>>10);')
        header.write_text(x)
    if mode == 'replay':
        # Use the native local mask in the recipient adaptation equation.
        # Only reads from other regions are replaced.
        x = change(header.read_text(),
            'if (!lane) global_boxes[(tick & 1u)*region_graph::roi_count + first_roi + region]=my_mask[region];',
            'if (!lane && period==1) global_boxes[tick*region_graph::roi_count+first_roi+region]=my_mask[region];')
        x = change(x,'return route ? global_boxes[(tick & 1u)*region_graph::roi_count + origin + slot] : 0u;',
                   'return route && period!=3 ? global_boxes[tick*region_graph::roi_count+origin+slot] : 0u;')
        header.write_text(x)
        p=t/'full_inference.cu'
        x='static int replay_mode=1;\nextern "C" void study_hold(int p){replay_mode=p;}\n'+p.read_text()
        p.write_text(change(x,'    int poll = 1;', '    boxes+=mailbox_words;\n    int poll = replay_mode;'))
    elif mode == 'split':
        x = header.read_text()
        # CUDA does not see the auditory drive. Tensor cells do not see
        # direct incoming current or the portal-dependent adaptation.
        x=change(x,'drive, activity[region]));','__float2half_rn(0.f), activity[region]));')
        x=change(x,'const __half2 input = __hadd2(unpack_half2(drive.b[p]), current[region]);',
                 '''const __half2 input = __hadd2(unpack_half2(drive.b[p]), __half2half2(
                          external[size_t(tick)*region_graph::roi_count+first_roi+region]));''')
        # Keep only tensor spike counts. This has no effect on propagation.
        x=change(x,'region_spikes[region] += fired & 0x00010001u;', '/* CUDA excluded from readout */')
        header.write_text(x)


def make(out):
    out.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,SHD_CUDA_ARCH='sm_86',SHD_INFERENCE_SCHEDULE='packed',
             FITS_NEURONS='7168',FITS_FIRST_WIDTH='512',FITS_TILE_WIDTH='6656',
             FITS_ARCH='86',FITS_READOUT_LR_SCALE='1',SNN_OUTPUT_CLASSES='20')
    def call(*args):
        print('building',*[Path(str(i)).name for i in args],flush=True)
        subprocess.run(list(map(str,args)),check=True,env=env,cwd=out)
    with tempfile.TemporaryDirectory() as td:
        base=Path(td)
        for f in root.iterdir():
            if f.name!='training':(base/f.name).symlink_to(f)
        t=base/'training'/'shd'
        shutil.copytree(root/'training'/'shd',t)
        for f in (root/'training').iterdir():
            if f.name!='shd':(t.parent/f.name).symlink_to(f)
        install_host(t)
        script=t/'build_full.sh'
        # Reuse object code when changing only the inference intervention.
        prepared=out/'async'
        if not (prepared/'region_inference_device.cuh').exists() or not all(
            (prepared/(u+'.o')).exists() for u in ('native_plan','native_relay','full_forward','full_inference')):
            call('bash',script,prepared,'beam-prepare')
        if not all((prepared/(u+'.o')).exists() for u in ('shd_full_cuda','full_backward','full_transport')):
            call('bash',script,prepared,'support')
        else:
            call('bash',script,prepared,'support-model')
        env['SHD_INFERENCE_LINK_BASE']=str(prepared)
        x=change(script.read_text(),'if [[ $'+'{2:-} == inference ]]; then\n    prepare_inference\n',
                 'if [[ $'+'{2:-} == inference ]]; then\n')
        # The C++ controller uses the public ABI directly.
        x=x[:x.index('rustc --edition 2021 -O -D warnings --cfg shd_native_inference')]
        script.write_text(x)
        for mode in ('async','clock','split','census','replay'):
            build=out/mode
            if mode!='async':
                build.mkdir(exist_ok=True)
                for name in ('native_plan.o','native_relay.o','full_forward.o','region_training_device.cuh',
                             'region_inference_device.cuh'):
                    shutil.copyfile(prepared/name,build/name)
                generate(t,build,mode)
                call('bash',script,build,'inference')
            call('bash',script,build)
        p=t/'fits_build.sh'
        p.write_text(p.read_text().split('rustc --edition')[0])
        call('bash',p,out/'fits')
    call('h5c++','-O3','-std=c++17',here/'shd_service.cpp','-ldl','-o',out/'service')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    make(p.parse_args().out.resolve())
