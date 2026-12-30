"""Separate writing from questioning and uniform level from channel variation."""
import argparse
from pathlib import Path
import numpy as np

from families import run, SYN, CELL
from paired import write


def study(root):
    d=root/'queries/0'
    # identify() used only training inputs and labels. On other20 the two
    # sets of input channels used for writing and asking are disjoint.
    pairs=np.loadtxt(d/'learned.txt',skiprows=1,dtype=int)
    write_port,query_port=pairs.T
    assert np.array_equal(np.sort(pairs.ravel()),np.arange(pairs.size))
    entries=[]
    def modify(title,initial,values,group):
        idx=np.flatnonzero(group=='input')
        g=values[idx].copy()
        assert len(g)==pairs.size
        if title=='restore_write':
            values[idx[write_port]]=initial[idx[write_port]]
        elif title=='restore_question':
            values[idx[query_port]]=initial[idx[query_port]]
        elif title=='mean_write':
            values[idx[write_port]]=g[write_port].mean(dtype=np.float64)
        else:
            raise ValueError(title)
        for phase,ports in [('write',write_port),('question',query_port)]:
            for kind,x in [('trained',g[ports]),('used',values[idx[ports]])]:
                entries.append(dict(name=title,phase=phase,kind=kind,n=len(x),zero=int((x==0).sum()),
                                    average=float(x.mean(dtype=np.float64)),
                                    minimum=float(x.min()),maximum=float(x.max()),
                                    std=float(x.std(dtype=np.float64))))
    run(root,dict(restore_write=SYN+CELL,restore_question=SYN+CELL,mean_write=SYN+CELL),modify)
    if entries:
        write(root/'families/levels.csv',entries)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    study(p.parse_args().root.resolve())
