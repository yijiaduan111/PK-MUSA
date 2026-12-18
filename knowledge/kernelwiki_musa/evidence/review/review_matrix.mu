#include <musa_runtime.h>
#include <musa_fp16.h>
#include <mma.h>
#include <mublas.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static void check(musaError_t status) {
  if (status != musaSuccess) { std::fprintf(stderr, "%s\n", musaGetErrorString(status)); std::exit(2); }
}
static void check_blas(mublasStatus status) {
  if (status != MUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "muBLAS: %d\n", int(status)); std::exit(3); }
}
__global__ void tile(const __half* a, const __half* b, float* c) {
  using namespace mtmusa::wmma;
  fragment<matrix_a,16,16,16,__half,row_major> af;
  fragment<matrix_b,16,16,16,__half,row_major> bf;
  fragment<accumulator,16,16,16,float> cf;
  fill_fragment(cf, 0.0f);
  load_matrix_sync(af, a, 16);
  load_matrix_sync(bf, b, 16);
  mma_sync(cf, af, bf, cf);
  store_matrix_sync(c, cf, 16, mem_row_major);
}
int main() {
  musaStream_t stream; check(musaStreamCreate(&stream));
  mublasHandle_t handle; check_blas(mublasCreate(&handle));
  check_blas(mublasSetStream(handle, stream));
  check_blas(mublasSetPointerMode(handle, MUBLAS_POINTER_MODE_HOST));
  const int shapes[][3] = {{1,1,1},{3,5,7},{31,17,33},{17,33,31},{32,9,65}};
  int count = 0;
  std::printf("{\"cases\":[");
  for (int mode=0; mode<2; ++mode) {
    for (int s=0; s<(mode ? 1 : 5); ++s) for (int seed=0; seed<3; ++seed) {
      int m=mode?16:shapes[s][0], n=mode?16:shapes[s][1], k=mode?16:shapes[s][2];
      std::vector<float> a(m*k), b(k*n), out(m*n, std::numeric_limits<float>::quiet_NaN());
      std::vector<__half> ah(m*k), bh(k*n);
      for (int i=0;i<m*k;++i) {
        a[i]=std::sin(float(i*7+seed*13)*0.137f)*0.7f;
        if (mode) { ah[i]=__float2half(a[i]); a[i]=__half2float(ah[i]); }
      }
      for (int i=0;i<k*n;++i) {
        b[i]=std::cos(float(i*3+seed*17)*0.213f)*0.6f;
        if (mode) { bh[i]=__float2half(b[i]); b[i]=__half2float(bh[i]); }
      }
      void *da, *db; float* dc;
      size_t element_bytes=mode?sizeof(__half):sizeof(float);
      check(musaMalloc(&da,a.size()*element_bytes)); check(musaMalloc(&db,b.size()*element_bytes));
      check(musaMalloc(reinterpret_cast<void**>(&dc),out.size()*sizeof(float)));
      check(musaMemcpyAsync(da,mode?static_cast<void*>(ah.data()):static_cast<void*>(a.data()),a.size()*element_bytes,musaMemcpyHostToDevice,stream));
      check(musaMemcpyAsync(db,mode?static_cast<void*>(bh.data()):static_cast<void*>(b.data()),b.size()*element_bytes,musaMemcpyHostToDevice,stream));
      // NaN sentinel makes missing writes visible. beta=0 must not depend on old C.
      check(musaMemcpyAsync(dc,out.data(),out.size()*sizeof(float),musaMemcpyHostToDevice,stream));
      if (mode) { tile<<<1,32,0,stream>>>(static_cast<__half*>(da),static_cast<__half*>(db),dc); check(musaGetLastError()); }
      else {
        float alpha=1.0f,beta=0.0f;
        check_blas(mublasSgemm(handle,MUBLAS_OP_N,MUBLAS_OP_N,n,m,k,&alpha,static_cast<float*>(db),n,static_cast<float*>(da),k,&beta,dc,n));
      }
      check(musaMemcpyAsync(out.data(),dc,out.size()*sizeof(float),musaMemcpyDeviceToHost,stream));
      check(musaStreamSynchronize(stream));
      double max_error=0.0; bool pass=true;
      for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        double expected=0.0; for(int q=0;q<k;++q) expected+=double(a[i*k+q])*double(b[q*n+j]);
        double err=std::fabs(double(out[i*n+j])-expected);
        max_error=std::fmax(max_error,err);
        pass=pass && std::isfinite(out[i*n+j]) && err <= 2e-5 + 2e-4*std::fabs(expected);
      }
      std::printf("%s{\"mode\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"seed\":%d,\"max_abs_error\":%.10g,\"passed\":%s}",count++?",":"",mode?"wmma":"sgemm",m,n,k,seed,max_error,pass?"true":"false");
      check(musaFree(da));check(musaFree(db));check(musaFree(dc));
      if(!pass){std::printf("]}\n");return 4;}
    }
  }
  check_blas(mublasDestroy(handle));check(musaStreamDestroy(stream));
  std::printf("],\"atol\":0.00002,\"rtol\":0.0002,\"reference\":\"float64 accumulation of actual stored inputs\"}\n");
}
