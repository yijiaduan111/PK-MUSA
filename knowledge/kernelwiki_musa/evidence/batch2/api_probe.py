"""Validate current C++ dispatch/alias and separate host/device compilation."""
from pathlib import Path
import hashlib,json,sys,time,traceback
BASE=Path('/root/autodl-tmp/dyj-musa')
ROOT=BASE/'KernelWeaver-MUSA/docs/research/musa-wiki-p1'
sys.path.insert(0,str(BASE/'KernelBench-MUSA/src'))
CPP=r'''
#include <torch/extension.h>
torch::Tensor transform(torch::Tensor x);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("transform", &transform); }
'''
DEVICE=r'''
#include <torch/extension.h>
#include <ATen/Dispatch.h>
#include <ATen/OpMathType.h>
#include <ATen/AccumulateType.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>
#include <musa_runtime.h>
#include <type_traits>
static_assert(std::is_same<at::acc_type<float,true>,float>::value,"acc_type is already a type");
static_assert(std::is_same<at::opmath_type<at::Half>,float>::value,"half math");
static_assert(std::is_same<at::opmath_type<at::BFloat16>,float>::value,"bfloat math");
template<class T> __global__ void affine(const T* x,T* y,int64_t n) {
  int64_t i=static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) {
    using M=at::opmath_type<T>;
    M value=static_cast<M>(x[i]);
    y[i]=static_cast<T>(value*M(2)+M(1));
  }
}
torch::Tensor transform(torch::Tensor x) {
  TORCH_CHECK(x.device().type()==c10::musa::kMUSA && x.is_contiguous(),"MUSA contiguous input required");
  const c10::musa::MUSAGuard guard(x.device());
  auto y=torch::empty_like(x);
  auto stream=c10::musa::getCurrentMUSAStream(x.get_device());
  if(x.numel()) {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half,at::ScalarType::BFloat16,
       x.scalar_type(),"wiki_affine",[&] {
         affine<scalar_t><<<(x.numel()+255)/256,256,0,stream.stream()>>>(
            x.data_ptr<scalar_t>(),y.data_ptr<scalar_t>(),x.numel());
       });
  }
  TORCH_CHECK(musaGetLastError()==musaSuccess,"launch failed");
  return y;
}
'''
def main():
    import torch,torch_musa
    from kernelbench.candidate import CandidateSubmission
    from kernelbench.extension import build_extension,load_extension
    report={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'torch':torch.__version__,'torch_musa':torch_musa.__version__,'cases':[]}
    try:
        raw=CPP+DEVICE
        c=CandidateSubmission(None,raw,hashlib.sha256(raw.encode()).hexdigest(),CPP,DEVICE,('transform',))
        artifact=build_extension(c,BASE/'cache/wiki-batch2-api',timeout=240,max_jobs=1,
                                 cxx_flags=['-O2'],musa_flags=['-O2'])
        report['artifact']=artifact.as_dict()
        module=load_extension(artifact)
        torch.manual_seed(17)
        with torch.musa.stream(torch.musa.Stream()):
            for dtype in [torch.float32,torch.float16,torch.bfloat16]:
                for n in [0,1,33,257,513]:
                    x=torch.randn(n).to(dtype)
                    actual=module.transform(x.to('musa')).cpu()
                    expected=(x.float()*2+1).to(dtype)
                    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
                    report['cases'].append({'dtype':str(dtype),'numel':n,'exact_match':True})
        report['status']='passed'
    except Exception:
        report.update(status='failed',exception=traceback.format_exc())
    (ROOT/'api_probe.json').write_text(json.dumps(report,indent=2)+'\n')
    if 'artifact' in report:
        import shutil
        shutil.copyfile(report['artifact']['log_path'],ROOT/'api_build.log')
    print(json.dumps(report,indent=2))
    return report['status']=='passed'
if __name__=='__main__':sys.exit(0 if main() else 1)
