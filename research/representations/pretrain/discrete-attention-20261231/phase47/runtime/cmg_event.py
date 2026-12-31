"""Exact event-boundary prefill with unchanged native streaming continuation."""
import ctypes as C
from pathlib import Path
from cmg_factor import NativeDecoder

class EventDecoder(NativeDecoder):
    def __init__(self,cp,*,state_cap=None,fallback=True,fallback_cap=None,library=None,direct_library=None):
        self.event_library=library or Path(__file__).with_name("cmg_event_kernel.so")
        self.direct_library=direct_library or Path(__file__).with_name("cmg_factor_kernel.so")
        super().__init__(cp,state_cap=state_cap,fallback=fallback,fallback_cap=fallback_cap,library=self.event_library)
        self.event_stats=None
    def prefill(self,raw):
        raw=bytes(raw)
        if self.raw or not self.handle:
            # This compiler is for a fresh known prefix; general exact streaming
            # remains the public default for later chunks.
            self.event_stats={"mode":"direct_existing_or_reference"};return super().prefill(raw)
        fn=getattr(self.lib,"cmg_event_prefill",None)
        result=None
        if fn is not None:
            fn.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t];fn.restype=C.c_void_p
            result=self._str(fn,C.c_char_p(raw),len(raw))
        if result is not None:
            import json
            self.event_stats={"mode":"event",**json.loads(result)}
            self.raw.extend(raw);return
        # Candidate native context may have been partially prepared. No bytes
        # were committed. Rebuild the unchanged direct decoder, then use its
        # checked exact fallback if necessary.
        self._release()
        NativeDecoder.__init__(self,self.cp,state_cap=self.state_cap,fallback=self.fallback,
              fallback_cap=self.fallback_cap,library=self.direct_library)
        self.event_stats={"mode":"direct_fallback"}
        return super().prefill(raw)
    def reset(self):
        super().reset();self.event_stats=None
    def stats(self):
        return {**super().stats(),"event":self.event_stats}
