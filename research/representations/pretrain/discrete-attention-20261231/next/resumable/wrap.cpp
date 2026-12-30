extern "C" int chunk_eval(const uint8_t* x,size_t n,size_t W,int d,const int*part,int B,int m,int64_t* dst){
 if(!x||!dst||!part||!W||n<=W||m<0||m>2||B<1||B>256)return 1;
 vector<Byte> in(x,x+n); Input z(in,W);z.d=d;copy(part,part+256,z.part.begin());
 auto keys=z.candidates();auto r=impls[m](z,0,z.T,B,keys);
 fill(dst,dst+257,0);dst[0]=r.base;for(size_t h=0;h<keys.size();h++)dst[keys[h]+1]=r.gain[h];
 return 0;
}