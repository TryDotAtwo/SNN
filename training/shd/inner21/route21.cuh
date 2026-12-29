        __half2 current[Regions];
        #pragma unroll
        for(int r=0;r<Regions;r++){
            const int sh=r==2?19:r*10;
            const unsigned a21=(route_a>>sh)&3u,b21=(route_b>>sh)&3u;
            const int sa21=int(a21&1)-int(a21>>1),sb21=int(b21&1)-int(b21>>1);
            const int c21=__reduce_add_sync(0xffffffffu,sa21*int(spikes_a)+sb21*int(spikes_b));
            current[r]=__float2half2_rn(float(c21)*scale);
        }
