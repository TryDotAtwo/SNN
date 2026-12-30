# SPDX-License-Identifier: Apache-2.0
"""Reproduce a primary comparison and its optional diagnostics on a GPU host."""
import argparse,os,sys,time,subprocess
from pathlib import Path
from urllib.request import urlopen

MAIN="fa456c48a4f8ed488e083aba92ed6ee430116d3d"
COMPAT="534727c6036fa0705e3ec3580285ceb790e3b16f"
INGRESS="8969e469a8df1aaf09851ef68201b37f7e292cee"
EXCHANGE="ddab5adbfbf5d5c37c7e3e3f6fb742fa8aba079d"
READER="86965ddc6478c8a55ea5a8519d50f01405a5a243"
API="4f8abc86bdade3d45bfb98839780954363192d26"
ADAPT="4be5e80111a540c3caef254bd0e24ddbc3716177"
TASKS="image series forecast speech separation memory anomaly control symbol events shd nmnist".split()
BASE="research/gpu-snn/ensemble"

def fetch(revision,files,dest):
    for filename in files.split():
        url=f"https://raw.githubusercontent.com/TryDotAtwo/SNN/{revision}/{BASE}/{filename}"
        for attempt in range(4):
            try:
                with urlopen(url,timeout=60) as stream:data=stream.read()
                break
            except OSError:
                if attempt==3:raise
                time.sleep(2**attempt)
        (dest/filename).write_bytes(data)

def main(task,root,finish,diagnostics):
    os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      PYTHONDONTWRITEBYTECODE="1")
    work=root.resolve()/task
    if work.exists() and any(work.iterdir()):raise ValueError("provide an empty per-task directory")
    work.mkdir(parents=True,exist_ok=True)
    output=work/"aggregates_and_private_weights"
    output.mkdir(mode=0o700)
    package=work/BASE
    def run(*args,cwd=package):
        if time.time()>=finish:raise TimeoutError("deadline")
        subprocess.run([sys.executable,"-u",*map(str,args)],cwd=cwd,check=True)
    fetch(MAIN,"bootstrap_peers.py",work)
    run("bootstrap_peers.py",MAIN,cwd=work)
    if task=="nmnist":
        fetch(COMPAT,"resume_nmnist.py",package)
        run("resume_nmnist.py",COMPAT,output,finish)
    else:run("peer_run.py",task,MAIN,output,finish)
    if not diagnostics:return
    if task=="symbol":
        fetch(READER,"resident3.py resident3.cu decode_cost.py",package)
        run("decode_cost.py",READER,output,finish)
        fetch(API,"resident3.py contacts3.py api_decode.py",package)
        run("api_decode.py",API,output)
    if task in ("shd","nmnist"):
        # In the live N-MNIST study the seven models were trained before
        # NumPy compatibility was fixed. A clean run uses COMPAT for all
        # eight and therefore stores the same seven under the COMPAT name.
        # Pass that actual source identity to each diagnostic without copying
        # weights, relabeling an archive or inducing the original failure.
        key=COMPAT if task=="nmnist" else MAIN
        for module,rev,files in (
            ("ingress",INGRESS,"ingress.py peers.py"),
            ("exchange",EXCHANGE,"exchange.py"),
            ("adaptive_warp",ADAPT,"warp3.cu engine3.py oracle3.py resident3.py resident3.cu adaptive_warp.py")):
            fetch(rev,files,package)
            program=("import sys,threadpoolctl,"+module+" as runner\n"
                     "runner.PARENT=sys.argv[1]\n"
                     "with threadpoolctl.threadpool_limits(limits=1):"
                     "runner.main(sys.argv[2],sys.argv[3],sys.argv[4],float(sys.argv[5]))")
            run("-c",program,key,task,rev,output,finish)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=TASKS)
    parser.add_argument("root",type=Path)
    parser.add_argument("--finish",type=float,default=float("inf"),help="Unix time to stop training")
    parser.add_argument("--diagnostics",action="store_true")
    main(**vars(parser.parse_args()))
