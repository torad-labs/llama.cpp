// Pinned host <-> device copy bandwidth per card, one card at a time and all cards at once.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

struct card { void * h; void * d; cudaStream_t s; };

static double one(card & c, int dev, size_t bytes, bool d2h, int reps) {
    CK(cudaSetDevice(dev));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<double> t;
    for (int r = 0; r < reps + 1; ++r) {
        CK(cudaEventRecord(a, c.s));
        if (d2h) CK(cudaMemcpyAsync(c.h, c.d, bytes, cudaMemcpyDeviceToHost, c.s));
        else     CK(cudaMemcpyAsync(c.d, c.h, bytes, cudaMemcpyHostToDevice, c.s));
        CK(cudaEventRecord(b, c.s));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        if (r) t.push_back(bytes / (ms / 1e3) / 1e9);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char ** argv) {
    int n; CK(cudaGetDeviceCount(&n));
    const size_t sizes[] = { 64ull << 20, 512ull << 20 };
    std::vector<card> cards(n);
    for (int i = 0; i < n; ++i) {
        CK(cudaSetDevice(i));
        CK(cudaHostAlloc(&cards[i].h, sizes[1], cudaHostAllocPortable));
        CK(cudaMalloc(&cards[i].d, sizes[1]));
        CK(cudaStreamCreateWithFlags(&cards[i].s, cudaStreamNonBlocking));
    }
    for (size_t bytes : sizes) {
        for (int d2h = 1; d2h >= 0; --d2h) {
            printf("size=%zuMiB dir=%s alone:", bytes >> 20, d2h ? "D2H" : "H2D");
            for (int i = 0; i < n; ++i) printf(" %.2f", one(cards[i], i, bytes, d2h, 7));
            std::vector<double> r(n);
            std::vector<std::thread> th;
            for (int i = 0; i < n; ++i) th.emplace_back([&, i]() { r[i] = one(cards[i], i, bytes, d2h, 7); });
            for (auto & t : th) t.join();
            double sum = 0; printf(" | together:");
            for (int i = 0; i < n; ++i) { printf(" %.2f", r[i]); sum += r[i]; }
            printf(" sum=%.2f GB/s\n", sum);
        }
    }
    return 0;
}
