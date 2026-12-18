#include <musa_runtime.h>
#include <musa_fp16.h>
#include <mma.h>
#include <mublas.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>

void check(musaError_t e) { if(e!=musaSuccess) {std::fprintf(stderr,"MUSA %s\n",musaGetErrorString(e));std::exit(2);} }
void blascheck(mublasStatus e) {if(e!=MUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"muBLAS status %d\n",(int)e);std::exit(3);}}

__global__ void wmma_tile(const __half* a,const __half* b,float* c) {
  using namespace mtmusa::wmma;
  fragment<matrix_a,16,16,16,__half,row_major> af;
  fragment<matrix_b,16,16,16,__half,row_major> bf;
  fragment<accumulator,16,16,16,float> cf;
  fill_fragment(cf,0.0f);
  load_matrix_sync(af,a,16);
  load_matrix_sync(bf,b,16);
  mma_sync(cf,af,bf,cf);
  store_matrix_sync(c,cf,16,mem_row_major);
}

int main(int argc,char** argv) {
  bool mma=argc>1 && std::strcmp(argv[1],"wmma")==0;
  musaStream_t stream;check(musaStreamCreate(&stream));
  mublasHandle_t handle=nullptr;
  if(!mma) {blascheck(mublasCreate(&handle));blascheck(mublasSetStream(handle,stream));blascheck(mublasSetPointerMode(handle,MUBLAS_POINTER_MODE_HOST));}
  std::printf("{\"mode\":\"%s\",\"cases\":[",mma?"wmma_fp16_fp32":"mublas_sgemm");
  for(int test=0;test<3;++test) {
    int m=mma?16:(test==0?3:test==1?16:31);
    int n=mma?16:(test==0?5:test==1?16:17);
    int k=mma?16:(test==0?7:test==1?16:33);
    std::vector<float>a(m*k),b(k*n),c(m*n),expected(m*n);
    for(int i=0;i<m*k;++i) a[i]=test==0 && mma ? ((i/k==i%k)?1.0f:0.0f):float((i*3+test)%17-8)/16;
    for(int i=0;i<k*n;++i) b[i]=float((i*5+2*test)%19-9)/16;
    for(int i=0;i<m;++i)for(int j=0;j<n;++j)for(int q=0;q<k;++q) expected[i*n+j]+=a[i*k+q]*b[q*n+j];
    float *dc;check(musaMalloc((void**)&dc,m*n*sizeof(float)));
    if(mma) {
      std::vector<__half> ah(m*k),bh(k*n);
      for(int i=0;i<m*k;++i)ah[i]=__float2half(a[i]);
      for(int i=0;i<k*n;++i)bh[i]=__float2half(b[i]);
      __half *da,*db;check(musaMalloc((void**)&da,m*k*sizeof(__half)));check(musaMalloc((void**)&db,k*n*sizeof(__half)));
      check(musaMemcpyAsync(da,ah.data(),m*k*sizeof(__half),musaMemcpyHostToDevice,stream));
      check(musaMemcpyAsync(db,bh.data(),k*n*sizeof(__half),musaMemcpyHostToDevice,stream));
      wmma_tile<<<1,32,0,stream>>>(da,db,dc);check(musaGetLastError());
      check(musaMemcpyAsync(c.data(),dc,m*n*sizeof(float),musaMemcpyDeviceToHost,stream));check(musaStreamSynchronize(stream));
      check(musaFree(da));check(musaFree(db));
    } else {
      float *da,*db;check(musaMalloc((void**)&da,m*k*sizeof(float)));check(musaMalloc((void**)&db,k*n*sizeof(float)));
      check(musaMemcpyAsync(da,a.data(),m*k*sizeof(float),musaMemcpyHostToDevice,stream));
      check(musaMemcpyAsync(db,b.data(),k*n*sizeof(float),musaMemcpyHostToDevice,stream));
      float alpha=1,beta=0;
      // Row-major C=A*B is column-major C^T=B^T*A^T with swapped operands.
      blascheck(mublasSgemm(handle,MUBLAS_OP_N,MUBLAS_OP_N,n,m,k,&alpha,db,n,da,k,&beta,dc,n));
      check(musaMemcpyAsync(c.data(),dc,m*n*sizeof(float),musaMemcpyDeviceToHost,stream));check(musaStreamSynchronize(stream));
      check(musaFree(da));check(musaFree(db));
    }
    float maxerr=0;for(int i=0;i<m*n;++i) maxerr=std::fmax(maxerr,std::fabs(c[i]-expected[i]));
    bool pass=maxerr<1e-4f;for(float x:c)pass=pass&&std::isfinite(x);
    std::printf("%s{\"m\":%d,\"n\":%d,\"k\":%d,\"max_abs_error\":%.9g,\"passed\":%s}",test?",":"",m,n,k,maxerr,pass?"true":"false");
    check(musaFree(dc));if(!pass){std::printf("]}\n");return 4;}
  }
  if(handle)blascheck(mublasDestroy(handle));
  check(musaStreamDestroy(stream));std::printf("]}\n");return 0;
}
