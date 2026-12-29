if(prediction){
    static FILE* probe=fopen("probe.bin","wb");
    static bool seen[2264]={};
    if(row<2264&&!seen[row]){
        seen[row]=true;
        float u[7000],a[7000];
        CUDA_CHECK(cudaMemcpy(u,u8_.get(),sizeof u,cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(a,a8_.get(),sizeof a,cudaMemcpyDeviceToHost));
        fwrite(&row,4,1,probe); fwrite(u,4,7000,probe); fwrite(a,4,7000,probe);
    }
}
