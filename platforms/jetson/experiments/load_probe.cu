// Bounded, single-context workload for the isolated Orin telemetry check.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
__global__ void probe(float *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float x=i*1e-5f;
    for (int j=0;j<4096;j++) x=fmaf(x,0.9999f,0.00003f);
    out[i]=x;
}
int main() {
    float *out=nullptr;
    if (cudaMalloc(&out, 256*128*sizeof(float))!=cudaSuccess) return 1;
    auto end=std::chrono::steady_clock::now()+std::chrono::seconds(20);
    while (std::chrono::steady_clock::now()<end) {
        probe<<<128,256>>>(out);
        // Finish each launch before checking the deadline so GPU work cannot queue up.
        if (cudaDeviceSynchronize()!=cudaSuccess) return 2;
    }
    cudaFree(out);
}
