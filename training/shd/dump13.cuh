if(prediction && count>100){
    static FILE* out13=fopen("states.bin","wb");
    float z[998],x[49900],g[7000],m[998]={},u[140]={};
    CUDA_CHECK(cudaMemcpy(z,state6_.get(),sizeof z,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(x,features_.get(),sizeof x,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g,u8_.get(),sizeof g,cudaMemcpyDeviceToHost));
    for(int t=0;t<50;t++){
        for(int j=0;j<998;j++)m[j]+=x[t*998+j]*.02f;
        for(int j=0;j<140;j++)u[j]+=g[t*140+j]*.02f;
    }
    fwrite(&row,4,1,out13);fwrite(z,4,998,out13);fwrite(m,4,998,out13);fwrite(u,4,140,out13);
}
