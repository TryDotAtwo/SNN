    const auto add21=[&](unsigned f21,unsigned pair21){
        unsigned lo=__ballot_sync(0xffffffffu,(pair21&65535u)!=0);
        unsigned hi=__ballot_sync(0xffffffffu,(pair21>>16)!=0);
        float a21=0,b21=0;
        const float* w21=slab+f21*1024+lane*32;
        #pragma unroll 1
        for(unsigned active=lo|hi;active;active&=active-1){
            int j21=__ffs(active)-1;
            float v=w21[j21];
            if((lo>>j21)&1u)a21+=v;
            if((hi>>j21)&1u)b21+=v;
        }
        return __floats2half2_rn(a21,b21);
    };
