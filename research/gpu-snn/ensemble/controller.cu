// SPDX-License-Identifier: Apache-2.0
#include "tile.cuh"

// One finite CTA holds an entire feedback domain. No CTA waits on another.
// mode 0: zero return. 1: own previous output. 2: independent replay.
// mode 3: same transmission but no lateral recurrent inhibition.
extern "C" __global__ void controller(
 const float* x,const unsigned* a,const float* drive,const float* limit,const float* leak,
 const float* gains,const float* read,const float* bias,const float* projection,
 const unsigned char* replay,unsigned char* trace,unsigned* sent, int* answer,
 int ticks,int width,int period,int classes,float retention,int mode,int replayN){
    extern __shared__ unsigned sh[];
    int w=threadIdx.x/32,lane=threadIdx.x%32,tid=threadIdx.x;
    int d=blockDim.x/4,rec=blockIdx.x,slots=(ticks+period-1)/period;
    unsigned* totals=sh+blockDim.x;
    unsigned* prev=totals+d;
    unsigned* next=prev+classes;
    Tile tile; tile.init(tid,a,drive,limit,leak,gains);
    float voltage=0;
    unsigned count=0,area=0;
    if(tid<classes) prev[tid]=0;
    __syncthreads();
    for(int s=0;s<slots;s++){
        float extra[4]={};
        if(s>0){
            for(int c=0;c<classes;c++){
                unsigned message=mode==2?replay[((rec%replayN)*slots+s-1)*classes+c]:prev[c];
                #pragma unroll
                for(int k=0;k<4;k++)
                    extra[k]+=projection[(c*blockDim.x+tid)*4+k]*float(message);
            }
            if(mode==0 || mode==3){
                #pragma unroll
                for(int k=0;k<4;k++) extra[k]=0;
            }
        }
        const int end=min(ticks,(s+1)*period),begin=s*period;
        count=0;
        for(int t=begin;t<end;t++){
            unsigned mask=tile.step(x[size_t(rec)*ticks+t],width,sh,t==begin?extra:nullptr);
            #pragma unroll
            for(int k=0;k<8;k++){
                unsigned bits=__ballot_sync(0xffffffff,(mask>>k)&1);
                if(lane==k) count+=__popc(bits);
            }
        }
        if(lane<8){
            totals[w*8+lane]=count;
            if(sent) sent[(size_t(rec)*slots+s)*d+w*8+lane]=count;
        }
        __syncthreads();
        if(tid<classes){
            float current=bias[tid];
            for(int j=0;j<d;j++)
                current+=read[tid*d+j]*(float(totals[j])/float(32*(end-begin)));
            unsigned inhibited=0;
            for(int c=0;c<classes;c++) if(c!=tid) inhibited+=prev[c];
            float z=retention*voltage+current;
            if(mode!=3 && classes>1) z-=float(inhibited)/float(classes-1);
            next[tid]=z>=1.f;
            voltage=z-float(next[tid]);
            area+=next[tid];
            trace[(size_t(rec)*slots+s)*classes+tid]=next[tid];
        }
        __syncthreads();
        if(tid<classes) prev[tid]=next[tid];
        __syncthreads();
    }
    if(tid==0){
        int best=0,score=-1;
        for(int c=0;c<classes;c++){
            int n=0;
            for(int s=0;s<slots;s++) n+=trace[(size_t(rec)*slots+s)*classes+c];
            if(n>score){best=c;score=n;}
        }
        answer[rec]=best;
    }
}
