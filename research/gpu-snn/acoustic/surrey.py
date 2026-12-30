"""Francombe (2017), Table 2 and section 3.2.
CC BY 4.0 source BRIRs. https://doi.org/10.15126/surreydata.00813511
"""


def read(mat):
    # The two dummy-head microphones are columns 1 and 2. Channel
    # identifiers 7 (FLc), 3 (FC), 8 (FRc) correspond to +30, 0, -30.
    h = mat['brir']
    assert h.shape == (65536,2,24)
    return h[:,:,[6,2,7]].transpose(2,0,1), 48000
