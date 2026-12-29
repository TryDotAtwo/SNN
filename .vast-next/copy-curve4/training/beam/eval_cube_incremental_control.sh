#!/usr/bin/env bash
# Run all timed searches on the same idle GPU. The fitted weights stay frozen.
set -euo pipefail
export CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_SPIKE_PACK=1
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_GRAPH=0 CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral
export CUBE_ROUTE_PANEL=large CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
export CUBE_EVENT_BLOCKS=9
case ${1:?specify held, shifted or static} in
    held)
        export CUBE_SPIKE_WEIGHTS=out/held/perm.bin
        CUBE_EVENT_MASKS=out/move09.hex cube-front/run pure-path-eval out/held held09
        unset CUBE_EVENT_BLOCKS CUBE_EVENT_MASKS
        cube-front/run pure-path-eval out/held held46
        ;;
    shifted)
        # Keep the 18 masks with their original multiplicities and break
        # only the move-to-mask assignment. The cells get the actual move.
        read -r -a masks < out/move09.hex
        [[ ${#masks[@]} == 18 ]]
        echo "${masks[@]:9:9}" "${masks[@]:0:9}" >out/shift09.hex
        export CUBE_EVENT_MASKS=out/shift09.hex CUBE_SPIKE_WEIGHTS=out/held/perm.bin
        cube-front/run pure-path-eval out/held shift09
        ;;
    static)
        export CUBE_EVENT_MASKS=out/fixed09.hex CUBE_SPIKE_WEIGHTS=out/static/perm.bin
        cube-front/run pure-path-eval out/static static09
        ;;
    *) exit 2 ;;
esac
