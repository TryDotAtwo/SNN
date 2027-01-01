// SPDX-License-Identifier: Apache-2.0
// One shared physical state or one emitted symbol per trajectory.
// The result buffer keeps unprojected predictions, as in resident::advance.
extern "C" __global__ void transition(float *state,const float *answers,const double *law,
                                       int world,int B,int T,int K,int t){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=B)return;
    const float *ys=answers+((long long)b*T+t)*K;
    if(world==1){
        float *s=state+3*b;
        double d[3],norm=0,rad=law[3];
        for(int k=0;k<3;++k){
            d[k]=fmin(rad,fmax(-rad,double(ys[k])-law[k]));
            norm+=d[k]*d[k];
        }
        for(int k=0;k<3;++k)s[k]=float(law[k]+d[k]/fmax(1.,sqrt(norm)/rad));
    }else if(world==2){
        float *s=state+2*b;
        double y=fmin(law[10],fmax(-law[10],double(ys[0])));
        double m=law[0]*s[0]+law[1]*s[1]+law[4]*y;
        double v=law[2]*s[0]+law[3]*s[1]+law[5]*y;
        double scale=sqrt(fmax(1.,m*(law[6]*m+law[7]*v)+v*(law[8]*m+law[9]*v)));
        s[0]=float(m/scale);s[1]=float(v/scale);
    }else{
        float *s=state+(long long)b*K;
        int best=0;
        for(int k=1;k<K;++k)if(ys[k]>ys[best])best=k;
        for(int k=0;k<K;++k)s[k]=float(k==best);
    }
}
