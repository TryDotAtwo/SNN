    // 3 banks of 32 presynaptic lanes x 32 output lanes per compute warp.
    unsigned pos21[3]={},neg21[3]={};
    #pragma unroll
    for(int f21=0;f21<3;++f21){
        #pragma unroll 4
        for(int j21=0;j21<32;++j21){
            float s21=slab[1024*f21+32*lane+j21];
            pos21[f21]|=unsigned(s21>0)<<j21;
            neg21[f21]|=unsigned(s21<0)<<j21;
        }
    }
    const auto add21 = [&](unsigned f21, unsigned pair21){
        unsigned l21=__ballot_sync(0xffffffffu,(pair21&65535u)!=0);
        unsigned h21=__ballot_sync(0xffffffffu,(pair21>>16)!=0);
        int lo21=__popc(l21&pos21[f21])-__popc(l21&neg21[f21]);
        int hi21=__popc(h21&pos21[f21])-__popc(h21&neg21[f21]);
        return __floats2half2_rn(lo21*(1.f/256),hi21*(1.f/256));
    };
