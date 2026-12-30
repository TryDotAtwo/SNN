# SPDX-License-Identifier: Apache-2.0
"""Different decoding contract after observing excessive insertions. Offline only."""
import argparse
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
import time
import audio_tasks
from device import Device, wait
import compact_panel, learn, spoken_control
from matrix import Study, save, show


class KnownCount(Study):
    def prepare(self):
        # One cut schedule per utterance, shared across ALL candidate models.
        labels=np.asarray(self.task["private"]["episodes"][:self.fit])
        self.number=labels.shape[1]
        variance=max(1.,float(self.task["mask"][:self.fit].sum(1).var(ddof=1)/self.number))
        start=time.perf_counter()
        self.bounds=[spoken_control._cuts(x[mask,:-1],self.number,variance)
                     for x,mask in zip(self.task["x"][self.fit:],self.task["mask"][self.fit:])]
        self.report["cut_s"]=time.perf_counter()-start

    def score(self,key,pred):
        start=time.perf_counter()
        # The last output is the training silence class. No transcript or
        # target duration at inference, no forced collapse of repeated digits.
        decoded=[[int(z[lo:hi,:-1].mean(0).argmax()) for lo,hi in zip(cuts,cuts[1:])]
                 for z,cuts in zip(pred,self.bounds)]
        row=dict(id=key,pool_s=time.perf_counter()-start)
        for label,a,b in (("val",self.fit,self.n),("test",self.n,self.count)):
            truth=self.task["private"]["episodes"][a:b]
            errors=[audio_tasks._distance(t,y) for t,y in zip(truth,decoded[a-self.fit:b-self.fit])]
            row[label]=dict(digit_error_rate=sum(errors)/sum(map(len,truth)),
                            exact_match=errors.count(0)/len(errors))
        self.report["rows"].append(row)

    def panel(self,key,recipe,all_heads=True,service=False,pre=None):
        z=self.execute(recipe)
        models=learn.readouts(self.dev,z,self.fitrows(z["message"]),self.Y,self.fitrows,
                              z.j.width or 1,self.seed,True,all_heads)
        for head,m in models.items():
            scores=self.dev.read(z,m)[self.fit:].get()
            self.score(key+"/"+head,scores)
        self.report["architectures"][key]=dict(heads=len(models))
        show("segmented",variant=key)
        return z,models["spiking"]

    def run(self):
        self.prepare()
        self.report["acoustic"]=spoken_control.evaluate(self.task,self.fit,self.seed)
        scores,_,_=compact_panel.run("speech",self.task,self.fit,self.seed)
        self.score("compact",scores)
        self.panel("connected",dict(width=0,emit=1,interval=self.interval,terminal=False))
        for width in [1]+self.dev.widths(self.dev.w): self.ensemble(width)
        rows=self.report["rows"]
        winner=min(rows,key=lambda r:r["val"]["digit_error_rate"])
        self.report["chosen"]=winner
        self.report["status"]="complete"
        self.checkpoint()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--revision",required=True)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    with threadpool_limits(limits=1):
        start=time.perf_counter()
        task=audio_tasks.load("speech",42)
        device=Device(42)
        stats=dict(task="speech",revision=args.revision,seed=42,source=task["meta"],
                   scope="follow-up, offline, fixed digit count from training; first study retained",
                   device=device.constraints)
        def checkpoint():
            stats["elapsed_s"]=time.perf_counter()-start
            save(args.out,stats)
        study=KnownCount("speech",task,42,device,stats,checkpoint)
        study.run()
        show("complete",rows=len(stats["rows"]),chosen=stats["chosen"],acoustic=stats["acoustic"])
