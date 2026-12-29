// Same episodes for every decoder. Score by distance to training centroids.
// The blind arm receives neither the channel's cue nor the output window.
constexpr int prot=16*K, nt=Ntest*K;
__device__ inline float pair_count(const unsigned* raw,int i,int b,int j){
 auto p=raw+(b*2*K+2*j)*P+(i>>5);
 return float(((*p>>(i&31))&1)+((p[P]>>(i&31))&1));
}
__global__ void expand_channel(const unsigned*raw,const int*order,const int*idx,int n,float*matrix){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 int k=blockIdx.y;
 if(i>=n)return;
 unsigned bit=packed(idx[i]);
 float v=0;
 if(k<prot){
  for(int a=0;a<8;a++)v+=pair_count(raw,bit,order[(k/K)*8+a],k%K);
  v*=.125f;
 }else v=pair_count(raw,bit,M+(k-prot)/K,(k-prot)%K);
 matrix[k*n+i]=v;
}
__global__ void match_center(const float*mat,int n,const float*dot,int*result){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=nt)return;
 float blind=-1e30f,clock=-1e30f;
 int b=0,c=0;
 for(int j=0;j<prot;j++){
  float val=2*dot[i*prot+j]-dot[nt*prot+j*prot+j];
  if(val>blind){blind=val;b=j;}
  if(j%K==i%K && val>clock){clock=val;c=j;}
 }
 result[i]=b;result[i+nt]=c;
}
void reconstruct(Blas& blas,Layout&l,const unsigned*raw,const int*ord,const std::vector<float>&target,
                 const int*pos,const std::vector<float>&bank,int tag,const char*name){
 int mx=0;
 for(int s=0;s<channels;s++)mx=std::max(mx,l.off[(s+1)*D]-l.off[s*D]);
 Device<float> a(size_t(mx)*(prot+nt)),dot(prot*(nt+prot));
 Device<int> pred(2*nt);
 std::vector<int> ids(nt*2);
 std::vector<float> answers[2];for(auto& v:answers)v.resize(channels*nt);
 int cue[2]={},time=0;
 const float one=1,zero=0;
 for(int s=0;s<channels;s++){
  int start=l.off[s*D],n=l.off[(s+1)*D]-start;
  expand_channel<<<dim3(grid(n),nt+prot),threads>>>(raw,ord+s*B,l.ids.get()+start,n,a.get());
  BLAS_CHECK(cublasSgemm(blas.get(),CUBLAS_OP_T,CUBLAS_OP_N,prot,nt,n,&one,a.get(),n,a.get()+n*prot,n,&zero,dot.get(),prot));
  BLAS_CHECK(cublasSgemm(blas.get(),CUBLAS_OP_T,CUBLAS_OP_N,prot,prot,n,&one,a.get(),n,a.get(),n,&zero,dot.get()+nt*prot,prot));
  match_center<<<grid(nt),threads>>>(a.get(),n,dot.get(),pred.get());
  pred.download(ids.data(),2*nt);
  for(int i=0;i<nt;i++){
   int example=(i/K)*channels+s,truth=0;
   for(int bit=0;bit<4;bit++)truth|=(target[example*(D+K)+bit]>.5f)<<bit;
   for(int m=0;m<2;m++){
    int choice=ids[i+nt*m];
    cue[m]+=(choice/K==truth);
    if(!m)time+=choice%K==i%K;
    answers[m][example*K+i%K]=bank[pos[choice/K]*(D+K)+D+choice%K];
   }
  }
 }
 for(int m=0;m<2;m++){
  auto q=quality(target,answers[m]);
  printf("read,%d,%s,%d,%.7f,%.7f,%.7f,%.7f,%.7f\n",tag,name,m,cue[m]/double(nt*channels),m?1.:time/double(nt*channels),q.r2[0],q.exact,q.rmse[0]);
 }
}
