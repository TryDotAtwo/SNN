#!/usr/bin/env bash
# Start on a separate GPU from the corresponding SNN.
set -euo pipefail
case "${1:?fresh or fixed}" in
 fresh) exec bash training/beam/scale/run.sh trans "${2:?3 or 4}" ;;
 fixed) exec bash training/beam/scale/fixed.sh trans "${2:?3 or 4}" ;;
 *) exit 2 ;;
esac
