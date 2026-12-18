#include <musa_runtime.h>
#include <math_constants.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>

void ck(musaError_t e){if(e!=musaSuccess){std::fprintf(stderr,"%s\n",musaGetErrorString(e));std::exit(2);}}
__global__ void copy_data(const float*x,float*y,int n,bool vectorized) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(vectorized) {
    int packs=n/4;
    if(i<packs)reinterpret_cast<float4*>(y)[i]=reinterpret_cast<const float4*>(x)[i];
    int tail=packs*4+i;
    if(tail<n)y[tail]=x[tail];
  } else if(i<n)y[i]=x[i];
}
__global__ void math_values(float*x){if(threadIdx.x==0){x[0]=MUSART_INF_F;x[1]=-MUSART_INF_F;x[2]=fmaf(2.0f,3.0f,1.0f);x[3]=expf(0.0f);x[4]=isnan(MUSART_NAN_F)?1.0f:0.0f;}}
int main(){
  musaStream_t s;ck(musaStreamCreate(&s));
  std::printf("{\"copy_cases\":[");int cases=0;
  for(int n:{1,3,4,5,257,1025})for(int offset:{0,1}){
    std::vector<float>h(n+offset),o(n);for(int i=0;i<n+offset;++i)h[i]=float(i-27);
    float *base,*y;ck(musaMalloc((void**)&base,(n+offset)*sizeof(float)));ck(musaMalloc((void**)&y,n*sizeof(float)));
    float*x=base+offset;
    bool vectorized=(reinterpret_cast<uintptr_t>(x)%alignof(float4)==0)&&(reinterpret_cast<uintptr_t>(y)%alignof(float4)==0);
    ck(musaMemcpyAsync(base,h.data(),h.size()*sizeof(float),musaMemcpyHostToDevice,s));
    copy_data<<<(n+255)/256,256,0,s>>>(x,y,n,vectorized);ck(musaGetLastError());
    ck(musaMemcpyAsync(o.data(),y,n*sizeof(float),musaMemcpyDeviceToHost,s));ck(musaStreamSynchronize(s));
    bool pass=true;for(int i=0;i<n;++i)pass=pass&&o[i]==h[i+offset];
    std::printf("%s{\"n\":%d,\"offset\":%d,\"vectorized\":%s,\"passed\":%s}",cases++?",":"",n,offset,vectorized?"true":"false",pass?"true":"false");
    ck(musaFree(base));ck(musaFree(y));if(!pass)return 3;
  }
  float*dv;float hv[5];ck(musaMalloc((void**)&dv,5*sizeof(float)));
  math_values<<<1,1,0,s>>>(dv);ck(musaGetLastError());ck(musaMemcpyAsync(hv,dv,sizeof(hv),musaMemcpyDeviceToHost,s));ck(musaStreamSynchronize(s));
  bool mathok=std::isinf(hv[0])&&hv[0]>0&&std::isinf(hv[1])&&hv[1]<0&&hv[2]==7&&hv[3]==1&&hv[4]==1;
  musaFuncAttributes attr;ck(musaFuncGetAttributes(&attr,copy_data));
  int active=0,minGrid=0,block=0;
  auto occ=musaOccupancyMaxActiveBlocksPerMultiprocessor(&active,copy_data,256,0);
  auto potential=musaOccupancyMaxPotentialBlockSize(&minGrid,&block,copy_data,0,0);
  musaEvent_t start,stop;ck(musaEventCreate(&start));ck(musaEventCreate(&stop));
  ck(musaEventRecord(start,s));for(int i=0;i<20;++i)math_values<<<1,1,0,s>>>(dv);
  ck(musaEventRecord(stop,s));ck(musaEventSynchronize(stop));float ms=0;ck(musaEventElapsedTime(&ms,start,stop));
  std::printf("],\"math_constants_and_fmaf\":%s,\"function_max_threads\":%d,\"static_shared_bytes\":%zu,\"occupancy_status\":%d,\"active_blocks_256\":%d,\"potential_status\":%d,\"suggested_block\":%d,\"event_total_ms_20_launches\":%.9g}\n",mathok?"true":"false",attr.maxThreadsPerBlock,attr.sharedSizeBytes,(int)occ,active,(int)potential,block,ms);
  ck(musaEventDestroy(start));ck(musaEventDestroy(stop));ck(musaFree(dv));ck(musaStreamDestroy(s));return mathok?0:4;
}
