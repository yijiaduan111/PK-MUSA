"""Bounded validation of the Wiki's extension, guard, stream and sum examples."""
from pathlib import Path
import hashlib
import json
import sys
import time
import traceback

BASE = Path('/root/autodl-tmp/dyj-musa')
PROJECT = BASE / 'KernelWeaver-MUSA'
OUT = PROJECT / 'docs/research/musa-wiki-p0'
sys.path.insert(0, str(BASE/'KernelBench-MUSA/src'))

CPP = r'''
#include <torch/extension.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>
#include <musa_runtime.h>
#include <musa_fp16.h>

void launch_sum_rows(const float*, float*, int64_t, int64_t, musaStream_t);

torch::Tensor sum_rows(torch::Tensor x) {
  TORCH_CHECK(x.device().type() == c10::musa::kMUSA, "expected MUSA tensor");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "expected contiguous rank-2 input");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "expected float32");
  const c10::musa::MUSAGuard guard(x.device());
  auto output = torch::empty({x.size(0)}, x.options());
  auto stream = c10::musa::getCurrentMUSAStream(x.get_device());
  if (x.size(0)) launch_sum_rows(x.data_ptr<float>(), output.data_ptr<float>(),
                               x.size(0), x.size(1), stream.stream());
  TORCH_CHECK(musaGetLastError() == musaSuccess, "sum launch failed");
  return output;
}

uint64_t current_stream() {
  return reinterpret_cast<uint64_t>(c10::musa::getCurrentMUSAStream().stream());
}

bool stream_guard_restores() {
  auto original = c10::musa::getCurrentMUSAStream();
  auto another = c10::musa::getStreamFromPool(false);
  bool changed = false;
  {
    c10::musa::MUSAStreamGuard guard(another);
    changed = c10::musa::getCurrentMUSAStream() == another;
  }
  return changed && c10::musa::getCurrentMUSAStream() == original;
}

float host_half_roundtrip() {
  return __half2float(__float2half(1.5f));
}

bool last_error_cycle() {
  int count = 0;
  TORCH_CHECK(musaGetDeviceCount(&count) == musaSuccess, "device query failed");
  musaGetLastError();
  auto status = musaSetDevice(count);
  return status == musaErrorInvalidDevice &&
         musaPeekAtLastError() == musaErrorInvalidDevice &&
         musaPeekAtLastError() == musaErrorInvalidDevice &&
         musaGetLastError() == musaErrorInvalidDevice &&
         musaPeekAtLastError() == musaSuccess;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sum_rows", &sum_rows);
  m.def("current_stream", &current_stream);
  m.def("stream_guard_restores", &stream_guard_restores);
  m.def("host_half_roundtrip", &host_half_roundtrip);
  m.def("last_error_cycle", &last_error_cycle);
}
'''

DEVICE = r'''
#include <musa_runtime.h>
#include <stdint.h>
__global__ void row_sum(const float* x, float* y, int64_t columns) {
  __shared__ float scratch[256];
  int tid = threadIdx.x;
  float value = 0;
  for (int64_t col = tid; col < columns; col += blockDim.x)
    value += x[static_cast<int64_t>(blockIdx.x) * columns + col];
  scratch[tid] = value;
  __syncthreads();
  for (int offset = 128; offset > 0; offset /= 2) {
    if (tid < offset) scratch[tid] += scratch[tid + offset];
    __syncthreads();
  }
  if (tid == 0) y[blockIdx.x] = scratch[0];
}
void launch_sum_rows(const float* x, float* y, int64_t rows, int64_t columns,
                     musaStream_t stream) {
  row_sum<<<rows, 256, 0, stream>>>(x, y, columns);
}
'''


def main():
    import torch
    import torch_musa
    from kernelbench.candidate import CandidateSubmission
    from kernelbench.extension import build_extension, load_extension
    record = {'environment': {'python': sys.version, 'executable': sys.executable,
                              'torch': torch.__version__, 'torch_musa': torch_musa.__version__},
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'cases': [], 'scope': 'small validation; no performance or multi-device claim'}
    candidate = CandidateSubmission(None, CPP+DEVICE, hashlib.sha256((CPP+DEVICE).encode()).hexdigest(),
                                    CPP, DEVICE, ('sum_rows',))
    start = time.monotonic()
    try:
        artifact = build_extension(candidate, BASE/'cache/wiki-validation-20261213',
                                   cxx_flags=['force_mcc', '-O2'], musa_flags=['-O2'],
                                   timeout=240, max_jobs=1)
        record['artifact'] = artifact.as_dict()
        extension = load_extension(artifact)
        record['build_and_load_seconds'] = time.monotonic()-start
        record['host_half_roundtrip'] = extension.host_half_roundtrip()
        assert record['host_half_roundtrip'] == 1.5
        record['last_error_cycle'] = extension.last_error_cycle()
        assert record['last_error_cycle']
        try:
            extension.sum_rows(torch.zeros(1, 1))
        except RuntimeError as exc:
            assert 'expected MUSA tensor' in str(exc)
            record['cpu_tensor_rejected'] = True
        else:
            raise AssertionError('CPU tensor must be rejected by the MUSA device check')
        torch.manual_seed(41)
        stream = torch.musa.Stream()
        default = torch.musa.default_stream()
        assert stream.musa_stream != default.musa_stream
        with torch.musa.stream(stream):
            record['current_stream_matches_python'] = extension.current_stream() == stream.musa_stream
            record['stream_guard_restores'] = extension.stream_guard_restores()
            assert record['current_stream_matches_python'] and record['stream_guard_restores']
            for rows, columns in [(3,n) for n in [0,1,31,32,33,127,128,129,255,256,257,513,1025]] + [(0,33)]:
                host = torch.randn(rows, columns)
                x = host.to('musa')
                actual = extension.sum_rows(x).cpu()
                expected = host.sum(dim=1)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
                record['cases'].append({'rows': rows, 'columns': columns,
                                        'max_abs_error': (actual-expected).abs().max().item() if rows else 0,
                                        'stream': 'nondefault', 'passed': True})
        record['python_stream_restored'] = torch.musa.current_stream().musa_stream == default.musa_stream
        assert record['python_stream_restored']
        record['status'] = 'passed'
    except Exception:
        record['status'] = 'failed'
        record['exception'] = traceback.format_exc()
        raise
    finally:
        (OUT/'wiki_runtime_validation.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record,indent=2), flush=True)


if __name__ == '__main__':
    main()
