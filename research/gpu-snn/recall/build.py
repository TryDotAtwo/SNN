"""Compile the existing SHD trainer and clocked evaluator for binary recall."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shd_build_study import root, install_host, generate
from shd_interventions import change
from shd_learn_build import projection


def compile_pair(out):
    out.mkdir(parents=True,exist_ok=True)
    t0 = time.monotonic()
    cap = subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap',
                                   '--format=csv,noheader'],text=True).splitlines()[0].strip()
    env = dict(os.environ, SHD_CUDA_ARCH='sm_'+cap.replace('.',''),
               SHD_INFERENCE_SCHEDULE='packed', SNN_OUTPUT_CLASSES='2')

    def run(*args):
        print('BUILD',*(Path(str(x)).name for x in args),flush=True)
        subprocess.run(list(map(str,args)),cwd=out,env=env,check=True)

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for f in root.iterdir():
            if f.name != 'training':
                (base/f.name).symlink_to(f)
        t = base/'training'/'shd'
        shutil.copytree(root/'training'/'shd',t)
        for f in (root/'training').iterdir():
            if f.name != 'shd':
                (t.parent/f.name).symlink_to(f)
        # The shared TU also ships a beam-search API with three child moves
        # and one parent. It requires >=4 logits and has no role in binary
        # classification. Omit that API completely from this temporary build.
        p = t/'shd_full_cuda.cu'
        raw = p.read_text()
        s, beam = raw.split('extern "C" void* beam_create(')
        assert 'void shd_destroy(' in s and 'shd_' not in ''.join(
            line.split('(')[0] for line in beam.splitlines() if line.startswith('extern "C"'))
        s = change(s,'static_assert(beam_bands <= bands && beam_moves <= classes);',
                   'static_assert(beam_bands <= bands && classes == 2);')
        s = change(s,'static_assert(beam_family_size <= classes);',
                   'static_assert(beam_family_size == beam_moves + 1);')
        p.write_text(s)
        install_host(t)
        projection(p)
        # Read the actual logits used by classify(), after the inference timer.
        s = change(p.read_text(),'static unsigned answer_out;',
                   'static unsigned answer_out; static float* digit_logits;')
        s = change(s,'answer_out=totals.answer;',
                   'answer_out=totals.answer; digit_logits=logits_.get();')
        p.write_text(s + r'''
extern "C" int study_logits(float *p){
    return cudaMemcpy(p,digit_logits,classes*sizeof(float),cudaMemcpyDeviceToHost);
}
''')
        script = t/'build_full.sh'
        # Keep the archived code and its integrity check intact. The overlay is
        # present in every translation unit of the study, including native_plan.
        overlay = Path(__file__).with_name('overlay.hpp').resolve()
        script.write_text(change(script.read_text(),'flags=(-O3',
                                 'flags=(-include "' + str(overlay) + '" -O3'))
        native = out/'async'
        run('bash',script,native,'beam-prepare')
        run('bash',script,native,'support')
        env['SHD_INFERENCE_LINK_BASE'] = str(native)
        run('bash',script,native)
        clock = out/'clock'
        clock.mkdir(exist_ok=True)
        for name in ('native_plan.o','native_relay.o','full_forward.o',
                     'region_training_device.cuh','region_inference_device.cuh'):
            shutil.copyfile(native/name,clock/name)
        generate(t,clock,'clock')
        x = change(script.read_text(), 'if [[ $'+'{2:-} == inference ]]; then\n    prepare_inference\n',
                   'if [[ $'+'{2:-} == inference ]]; then\n')
        script.write_text(x[:x.index('rustc --edition 2021 -O -D warnings --cfg shd_native_inference')])
        run('bash',script,clock,'inference')
        run('bash',script,clock)
    print('BUILT',cap,time.monotonic()-t0,flush=True)


if __name__ == '__main__':
    compile_pair(Path(sys.argv[1]).resolve())
