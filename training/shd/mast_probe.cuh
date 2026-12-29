#include "mast_persistent.cuh"
__global__ void replicate_sample(float*);
static unsigned* probe_out;
constexpr int F=62;
__global__ void probe_counts(const half*tape,const shape::Region*regions,full_shd::Thresholds cut,unsigned*out){
 int r=blockIdx.x;auto q=regions[r];
 int nt=q.tiles*128;
 unsigned group=min(r/16,61);
 for(int j=threadIdx.x;j<q.cells;j+=blockDim.x){
  int c=q.warp*1920+(j<nt?(q.first_tile%12)*128+j:1536+(q.first_pair%6)*64+j-nt);
  float u=full_shd::threshold_float(cut,full_shd::threshold_module(c));
  int type=j<nt?2:4;
  for(int k=0;k<2;k++){
   int off=c+(k?8:30)*shape::neurons;
   int count=int(__half2float(tape[off])>=u)+int(__half2float(tape[off+shape::neurons])>=u);
   if(count){
    atomicAdd(out+(type+k)*F+group,count);
    if(r<992&&c>=q.portal_cell&&c<q.portal_cell+30)atomicAdd(out+k*F+group,count);
   }
  }
 }
}
void probe_gradient(const half*d,const shape::Region*regions){
 constexpr int n=shape::neurons;
 std::vector<shape::Region> roi(R);
 std::vector<unsigned short> values(size_t(n)*64);
 CUDA_CHECK(cudaMemcpy(roi.data(),regions,R*sizeof(shape::Region),cudaMemcpyDeviceToHost));
 CUDA_CHECK(cudaMemcpy(values.data(),d,values.size()*2,cudaMemcpyDeviceToHost));
 std::vector<int> type(n);for(int c=0;c<n;c++)type[c]=c%1920<1536?2:1;
 for(int j=0;j<992;j++)for(int l=0;l<30;l++)type[roi[j].portal_cell+l]=0;
 static std::vector<unsigned char> ever(n);
 int size[3]{},hit[3]{},total[3]{};
 double mass[3][4]{},lut[32768]{};
 for(int i=0;i<31744;i++)lut[i]=std::ldexp((i&1023)+(i>=1024?1024.:0.),std::max(1,i>>10)-25)/loss_scale;
 std::vector<unsigned char> used(n);
 for(int t=0;t<64;t++)for(int c=0;c<n;c++){
  int x=values[t*n+c]&32767;if(!x)continue;
  if(x>=31744)throw std::runtime_error("nonfinite gradient");
  ever[c]=used[c]=1;mass[type[c]][t/16]+=lut[x];
 }
 for(int c=0;c<n;c++){int j=type[c];size[j]++;total[j]+=ever[c];hit[j]+=used[c];}
 for(int j=0;j<3;j++)printf("grad %d size %d nonzero %d union %d L1 %.8g %.8g %.8g %.8g\n",j,size[j],hit[j],total[j],mass[j][0],mass[j][1],mass[j][2],mass[j][3]);
}

int probe_run(ChaosNative&net,float*x,float*y,float*p,float*g){
 auto&m=chaos::mast();
 Device<unsigned> z(6*F);
 struct Record{unsigned count[6*F];};
 std::vector<Record> records[3];std::vector<Example> cases[3];
 for(int part=0;part<3;part++){
  auto&v=m.rows[part];int tick=0;bool measured=false;
  for(int i=0;i<int(v.size());i++){
   if(!i||v[i].id!=v[i-1].id){tick=0;measured=false;prefix=false;}
   auto a=v[i].a;float input[28]{};
   bool changed=false;
   for(int k=0;k<16;k++)input[k]=.5+(a[k]-m.mean[k])/m.scale[k];
   for(int k=16;k<28;k++){int j=16+k%4;input[k]=.5+(a[j]-a[j+4])/120.;}
   if(tick)for(int j=20;j<24;j++)changed|=a[j]!=v[i-1].a[j];
   bool eligible=tick>=2&&!changed;
   bool back=prefix;
   prefix=part==1&&!measured&&tick>=100&&changed&&i+1<int(v.size())&&v[i+1].id==v[i].id;
   if(prefix)measured=true;
   CUDA_CHECK(cudaMemcpy(x,input,sizeof(input),cudaMemcpyHostToDevice));
   replicate_sample<<<7,256>>>(x);
   probe_out=eligible?z.get():nullptr;if(eligible)z.zero();
   net.continuous(tick++,x,y,p,back?g:nullptr);
   if(eligible){
    Record rec{};z.download(rec.count,6*F);records[part].push_back(rec);
    Example e{};e.z[0]=1;
    for(int k=0;k<16;k++)e.z[1+k]=input[k]-.5;
    for(int k=0;k<4;k++){
     e.z[17+k]=(a[20+k]-m.mean[16+k])/m.scale[16+k];
     e.z[21+k]=v[i-1].a[20+k]-v[i-2].a[20+k];
     e.delta[k]=a[16+k]-a[20+k];
    }
    cases[part].push_back(e);
   }
  }
  printf("part %d n %zu\n",part,cases[part].size());
 }
 for(int mode=-1;mode<7;mode++){
  int n=mode<0?25:mode==6?149:87;
  if(mode>=0)for(int s=0;s<3;s++)for(size_t i=0;i<cases[s].size();i++)
   for(int j=0;j<n-25;j++)cases[s][i].z[25+j]=records[s][i].count[(mode==6?0:mode*F)+j]/1024.;
  auto f=train_delta(cases[0],cases[1],n);
  printf("mode %d test %.7f\n",mode,f.error(cases[2]));
 }
 return 0;
}
