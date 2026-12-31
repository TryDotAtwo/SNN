"""Materialize unchanged reusable core from frozen scorer; does not edit it."""
from pathlib import Path
import hashlib
src=Path('semantic_prompt.cpp').read_bytes()
marker=b'\nint main(int argc,char**argv){'
if src.count(marker)!=1:raise RuntimeError("frozen scorer main boundary")
core=src.split(marker,1)[0]+b'\n'
Path('semantic_prompt_affine_base.hpp').write_bytes(core)
print(dict(frozen_source_sha=hashlib.sha256(src).hexdigest(),derived_core_sha=hashlib.sha256(core).hexdigest(),core_bytes=len(core)))

