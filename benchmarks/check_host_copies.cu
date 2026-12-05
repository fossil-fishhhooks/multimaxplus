// Host-copy lifetime regression; validate_demag.sh builds and runs this.
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include "gpubuffer.hpp"

__global__ void delayCopy() {
  const unsigned long long start = clock64();
  while (clock64() - start < 100000000ULL) {}
}

int main() {
  constexpr int count = 65536;
  double* host;
  checkCudaError(cudaMallocHost(&host, count * sizeof(double)));
  std::fill(host, host + count, 7.);
  // Reuse a pool allocation so cudaMalloc cannot incidentally wait for the delay.
  { GpuBuffer<double> warm(count); }
  delayCopy<<<1, 1, 0, getCudaStream()>>>();
  checkCudaError(cudaPeekAtLastError());
  GpuBuffer<double> values(count, host);
  std::fill(host, host + count, -1.);
  const auto copied = values.getData();
  const bool correct = std::all_of(copied.begin(), copied.end(), [](double v) { return v == 7.; });
  checkCudaError(cudaFreeHost(host));
  if (!correct) {
    std::cerr << "FAIL: upload constructor returned before consuming pinned host input\n";
    return 1;
  }
  checkCudaError(cudaMemsetAsync(values.get(), 0, count * sizeof(double), getCudaStream()));
  double* downloaded = values.getHostCopy();
  const bool zero = std::all_of(downloaded, downloaded + count, [](double v) { return v == 0.; });
  delete[] downloaded;
  if (!zero) return 2;
  GpuBuffer<double> empty;
  if (!empty.getData().empty()) return 3;
  std::cout << "Pinned upload lifetime, completed download and empty buffer: PASS\n";
}
