#include <musa_runtime.h>
#include <cstdio>
#include <vector>

static bool check(musaError_t status, const char* operation) {
  if (status == musaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", operation, musaGetErrorString(status));
  return false;
}

// All threads participate, including those with no valid input element.
__global__ void partial_sum(const int* input, int* output, int count) {
  __shared__ int tile[256];
  int lane = threadIdx.x;
  int index = blockIdx.x * blockDim.x + lane;
  tile[lane] = index < count ? input[index] : 0;
  __syncthreads();
  for (int offset = 128; offset > 0; offset /= 2) {
    if (lane < offset) tile[lane] += tile[lane + offset];
    __syncthreads();
  }
  if (lane == 0) output[blockIdx.x] = tile[0];
}

int main() {
  musaStream_t stream;
  if (!check(musaStreamCreate(&stream), "stream create")) return 1;
  std::printf("{\"cases\":[");
  bool first = true;
  for (int n : {1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 513, 1025}) {
    std::vector<int> input(n);
    long expected = 0;
    for (int i = 0; i < n; ++i) expected += (input[i] = i % 11 - 5);
    int blocks = (n + 255) / 256;
    std::vector<int> output(blocks);
    int *x, *y;
    if (!check(musaMalloc((void**)&x, n * sizeof(int)), "allocate input") ||
        !check(musaMalloc((void**)&y, blocks * sizeof(int)), "allocate output")) return 1;
    if (!check(musaMemcpyAsync(x, input.data(), n * sizeof(int), musaMemcpyHostToDevice, stream), "copy input")) return 1;
    partial_sum<<<blocks, 256, 0, stream>>>(x, y, n);
    if (!check(musaGetLastError(), "launch") ||
        !check(musaMemcpyAsync(output.data(), y, blocks * sizeof(int), musaMemcpyDeviceToHost, stream), "copy output") ||
        !check(musaStreamSynchronize(stream), "stream synchronize")) return 1;
    long actual = 0;
    for (int value : output) actual += value;
    std::printf("%s{\"n\":%d,\"expected\":%ld,\"actual\":%ld,\"passed\":%s}",
                first ? "" : ",", n, expected, actual, actual == expected ? "true" : "false");
    first = false;
    if (!check(musaFree(x), "free input") || !check(musaFree(y), "free output")) return 1;
    if (actual != expected) return 2;
  }
  if (!check(musaStreamDestroy(stream), "stream destroy")) return 1;
  std::printf("],\"block_threads\":256,\"shuffle_used\":false,\"passed\":true}\n");
}
