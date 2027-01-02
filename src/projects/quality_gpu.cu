// Optional grayscale and separable Lanczos reduction. One caller and one bounded workspace.
#include <cuda_runtime.h>
#include <nvml.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {
constexpr int shift = 22;
constexpr size_t capacity = 64 * 1024 * 1024;
unsigned char *buffer = nullptr;
cudaStream_t stream;
int last_w = 0, last_h = 0;

double sinc(double x) {
    const double a = M_PI * x;
    return x == 0 ? 1 : sin(a) / a;
}

bool coefficients(int n, int out, int *device) {
    std::vector<int> table(n * out);
    std::vector<double> row(n);
    const double step = double(n) / out, scale = std::max(1., step);
    for (int j = 0; j < out; ++j) {
        double sum = 0;
        for (int i = 0; i < n; ++i) {
            double x = (i + .5 - (j + .5) * step) / scale;
            row[i] = fabs(x) < 3 ? sinc(x) * sinc(x / 3) : 0;
            sum += row[i];
        }
        for (int i = 0; i < n; ++i)
            table[j*n+i] = lround((row[i] / sum) * (1 << shift));
    }
    return cudaMemcpyAsync(device, table.data(), table.size()*sizeof(int), cudaMemcpyHostToDevice, stream)
        == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
}

template<bool horizontal>
__global__ void reduce(const unsigned char *in, const int *weights, unsigned char *out, int n) {
    int k = blockIdx.x, t = threadIdx.x;
    int base = horizontal ? k / 9 * n : k % 9;
    const int *coef = weights + (horizontal ? k % 9 : k / 9)*n;
    int sum = 0;
    for (int i = t; i < n; i += blockDim.x) {
        if (!coef[i]) continue;
        int value;
        if (horizontal) {
            const unsigned char *rgb = in + 3*(base+i);
            value = (19595*rgb[0] + 38470*rgb[1] + 7471*rgb[2] + 32768) >> 16;
        } else value = in[base + i*9];
        sum += coef[i] * value;
    }
    __shared__ int partial[128];
    partial[t] = sum;
    for (int stride = 64; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) partial[t] += partial[t + stride];
    }
    if (!t) out[k] = min(255, max(0, (partial[0] + (1 << (shift-1))) >> shift));
}
}

extern "C" int available(const char *uuid) {
    static const bool initialized = nvmlInit_v2() == NVML_SUCCESS;
    nvmlDevice_t device;
    nvmlUtilization_t load;
    nvmlMemory_t memory;
    return initialized && nvmlDeviceGetHandleByUUID(uuid, &device) == NVML_SUCCESS
        && nvmlDeviceGetUtilizationRates(device, &load) == NVML_SUCCESS && load.gpu < 20
        && nvmlDeviceGetMemoryInfo(device, &memory) == NVML_SUCCESS && memory.free >= (8ULL << 30);
}

extern "C" void release_workspace() {
    if (buffer) {
        cudaStreamSynchronize(stream);
        cudaFree(buffer);
        cudaStreamDestroy(stream);
        buffer = nullptr;
        last_w = last_h = 0;
        cudaDeviceReset();
    }
}

extern "C" int thumbnail(const unsigned char *input, int w, int h, unsigned char *output) {
    if (w < 10 || h < 9 || w > 16384 || h > 16384) return 0;
    const size_t bytes = 3ULL*w*h;
    if (bytes + 9*h + 72 + (9*w+8*h)*sizeof(int) > capacity) return 0;
    if (!buffer) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count != 1 ||
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return 0;
        if (cudaMalloc(&buffer, capacity) != cudaSuccess) {
            cudaStreamDestroy(stream);
            cudaDeviceReset();
            return 0;
        }
    }
    int *x = reinterpret_cast<int *>(buffer), *y = x+9*w;
    unsigned char *rgb = reinterpret_cast<unsigned char *>(y+8*h), *tmp = rgb+bytes, *small = tmp+9*h;
    if (w != last_w || h != last_h) {
        last_w = last_h = 0;
        if (!coefficients(w, 9, x) || !coefficients(h, 8, y)) return 0;
        last_w = w;
        last_h = h;
    }
    if (cudaMemcpyAsync(rgb, input, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return 0;
    reduce<true><<<9*h,128,0,stream>>>(rgb,x,tmp,w);
    reduce<false><<<72,128,0,stream>>>(tmp,y,small,h);
    return cudaGetLastError() == cudaSuccess
        && cudaMemcpyAsync(output, small, 72, cudaMemcpyDeviceToHost, stream) == cudaSuccess
        && cudaStreamSynchronize(stream) == cudaSuccess;
}
