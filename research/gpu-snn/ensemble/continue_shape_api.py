# SPDX-License-Identifier: Apache-2.0
"""Migration of a queued API job after checkpoint retention was enabled."""
import sys
from threadpoolctl import threadpool_limits
from retained_cell_api import run

if __name__=="__main__":
    if sys.argv[1]!="f908b095c9cf5e4c4c01a279aa6d15d89c2996ab":raise ValueError("not the queued job")
    with threadpool_limits(limits=1):run("bbd0c4efa0addb5142ecbc520766097f57c2652c",sys.argv[2])
