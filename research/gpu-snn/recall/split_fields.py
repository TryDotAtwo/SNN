"""Separate neuron and module parameters from shared drive on late synapses."""
import argparse
from pathlib import Path
from families import run,SYN


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    run(args.root.resolve(),dict(local=SYN+('bias','module'),drive=SYN+('region','input')))
