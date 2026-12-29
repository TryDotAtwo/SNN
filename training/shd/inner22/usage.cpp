#include <cstdio>
#include <cstdint>
static float m[552*6144];
static unsigned a[1059840];
int main(int argc,char**argv){
 if(!fread(m,sizeof(m),1,fopen("masked","rb"))||!fread(a,sizeof(a),1,fopen("used.bin","rb")))return 1;
 long links=0,used=0,events=0,spikes=0,cells=0,targets=0;
 for(int w=0;w<552;w++)for(int g=0;g<60;g++)for(int i=0;i<32;i++){
 int offset=32*(60*w+g);cells+=a[offset+i]>0;spikes+=a[offset+i];bool hit=false;
 for(int j=0;j<32;j++)if(m[w*6144+1024*(g/24)+32*i+j]!=0){
 links++;used+=a[offset+j]>0;events+=a[offset+j];hit|=a[offset+j]>0;
 }
 targets+=hit;
 }
 printf("%s,%ld,%ld,%ld,%ld,%ld,%ld\n",argv[1],links,used,events,spikes,cells,targets);
}
