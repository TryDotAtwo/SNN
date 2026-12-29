"""Assemble a paired SHD training study without editing the reference checkout.

The model, kernels, optimizer, split and schedule are the archived ones.
A single training binary handles both the full and projected parameter
spaces. The projection affects only the local links between populations.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from shd_build_study import root, here, install_host, generate
from shd_interventions import change


def projection(path):
    text = path.read_text()
    # This check concerns the support graph. Both transport paths, the
    # ring and every positive encoded route stay enabled in modes 25,31.
    text = change(text, 'std::stoi(std::getenv("SNN_RETAIN"))!=31',
                  '(std::stoi(std::getenv("SNN_RETAIN"))&25)!=25')
    text = change(text, 'bool lattice_;', '''bool lattice_;
    bool cut_both_ = false;''')
    original = 'full_shd::native_initial_weights(weights.data(), seed);'
    text = change(text, original, original + r'''
        if (const char* arm = std::getenv("STUDY_TRAIN_ARM")) {
            if (!regional_ || lattice_ || continuous_ || mode_ != Mode::Full ||
                std::getenv("SNN_RETAIN"))
                throw std::invalid_argument("expected unmodified full-adaptive training");
            if (std::string(arm) == "cut") cut_both_=true;
            else if (std::string(arm) != "joint")
                throw std::invalid_argument("unknown training arm");
            size_t removed=0, count=0;
            for (int w=0; w<shape::warps; ++w) {
                auto B=weights.begin()+w*shape::slab_stride;
                for (int j=0;j<shape::slab_stride;++j) {
                    if ((j>=shape::cuda_weight_offset && j<shape::cuda_bias_offset) ||
                        j>=shape::cuda_return_offset) {
                        ++count;
                        if (cut_both_) { B[j]=0.f; ++removed; }
                    }
                }
            }
            std::fprintf(stderr,"PROJECT,%s,%zu,%zu,%d,%d,%d,%d,%d\n",
                arm,count,removed,shape::warps,shape::slab_stride,
                shape::cuda_weight_offset,shape::cuda_bias_offset,shape::cuda_return_offset);
        }''')
    # This kernel already visits each synaptic master gradient once before
    # the only Adam step. A group at zero has precisely zero scale adjoint.
    # Its two moment vectors are initialized at zero. Keeping their inputs
    # zero ensures all later master and quantized synaptic values stay zero.
    target = '__global__ void quant_step_gradient(const float* master, const float* scales, float* weights, float* destination)'
    text = change(text, target, target[:-1] + ', bool cut_both)')
    loop = 'for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {'
    text = change(text, loop + '\n        const float value = master[base + i] / step;',
                  loop + '''
        if (cut_both && family != 0) {
            weights[base+i] = 0.f;
            continue;
        }
        const float value = master[base + i] / step;''')
    text = change(text, 'gradient_.get(), gradient_.get() + quant_offset());',
                  'gradient_.get(), gradient_.get() + quant_offset(), cut_both_);')
    path.write_text(text)


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    cap = subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],
                                  text=True).splitlines()[0].strip().replace('.', '')
    env = dict(os.environ, SHD_CUDA_ARCH='sm_'+cap, SHD_INFERENCE_SCHEDULE='packed',
               SNN_OUTPUT_CLASSES='20')
    print('CAPABILITY', cap, flush=True)
    def run(*args):
        print('BUILD', *(Path(str(x)).name for x in args), flush=True)
        subprocess.run(list(map(str,args)), cwd=output, env=env, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        for f in root.iterdir():
            if f.name!='training':
                (base/f.name).symlink_to(f)
        t=base/'training'/'shd'
        shutil.copytree(root/'training'/'shd',t)
        for f in (root/'training').iterdir():
            if f.name!='shd':
                (t.parent/f.name).symlink_to(f)
        install_host(t)
        projection(t/'shd_full_cuda.cu')
        script=t/'build_full.sh'
        native=output/'async'
        run('bash',script,native,'beam-prepare')
        run('bash',script,native,'support')
        env['SHD_INFERENCE_LINK_BASE']=str(native)
        run('bash',script,native)
        clock=output/'clock'
        clock.mkdir(exist_ok=True)
        for name in ('native_plan.o','native_relay.o','full_forward.o',
                     'region_training_device.cuh','region_inference_device.cuh'):
            shutil.copyfile(native/name,clock/name)
        generate(t,clock,'clock')
        # Keep the generated cooperative header. Link identical support
        # code into the inference-only library without rebuilding Rust.
        x=change(script.read_text(),'if [[ $'+'{2:-} == inference ]]; then\n    prepare_inference\n',
                 'if [[ $'+'{2:-} == inference ]]; then\n')
        script.write_text(x[:x.index('rustc --edition 2021 -O -D warnings --cfg shd_native_inference')])
        run('bash',script,clock,'inference')
        run('bash',script,clock)
    run('h5c++','-O3','-std=c++17',root/'training/shd/prepare_shd.cpp','-o',output/'prepare')
    run('h5c++','-O3','-std=c++17',here/'shd_service.cpp','-ldl','-o',output/'service')
    print('BUILD_SECONDS',time.monotonic()-start,flush=True)


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
