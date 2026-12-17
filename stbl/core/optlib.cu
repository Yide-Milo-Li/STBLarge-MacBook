// Optional libraries (core/optlib.h): the loader, and the forwarding functions for cuBLAS. model.cu includes it at file
// scope (not in the anonymous namespace: the forwarders are the extern "C" functions the headers declare).

// The directory of this library, with the trailing slash ("" if unknown): an optional library may sit beside it.
inline std::string opt_self_dir() {
    Dl_info i;
    if (!dladdr((void *)&opt_self_dir, &i) || !i.dli_fname) return "";
    const std::string s = i.dli_fname;
    const size_t k = s.rfind('/');
    return k == std::string::npos ? "" : s.substr(0, k + 1);
}

// The first of `names` that opens, beside this library or where the system finds it. Throws with what `feature` needed.
inline void *opt_open(const char *feature, std::initializer_list<const char *> names, int flags = RTLD_NOW | RTLD_LOCAL) {
    const std::string dir = opt_self_dir();
    std::string tried, why;
    for (const char *n : names) {
        if (!dir.empty())
            if (void *h = dlopen((dir + n).c_str(), flags)) return h;
        if (void *h = dlopen(n, flags)) return h;
        if (const char *e = dlerror()) why = e;
        tried += (tried.empty() ? "" : ", ") + std::string(n);
    }
    throw std::runtime_error(std::string(feature) + " needs a library that could not be loaded (" + tried + "): " + why);
}

inline void *opt_sym(void *lib, const char *feature, const char *name) {
    if (void *p = dlsym(lib, name)) return p;
    throw std::runtime_error(std::string(feature) + ": the library has no " + name);
}

#define OPT_HIDDEN __attribute__((visibility("hidden")))

template <class R, class... A>
inline R opt_call(void *fn, A... a) {
    return ((R (*)(A...))fn)(a...);
}

#ifdef STBL_HAVE_CUBLAS
inline void *opt_cublas(const char *name) {
    static void *lib = [] {
        const std::string dir = opt_self_dir();  // a copy beside this library: its companion first, by path
        for (const char *lt : {"libcublasLt.so.13", "libcublasLt.so.12"})
            if (!dir.empty() && dlopen((dir + lt).c_str(), RTLD_NOW | RTLD_GLOBAL)) break;
        return opt_open("STBL_PF_FAST (the fast prefill)", {"libcublas.so.13", "libcublas.so.12", "libcublas.so"});
    }();
    return opt_sym(lib, "STBL_PF_FAST", name);
}
// With nvcc, <cublas_v2.h> declares these __host__ __device__ (CUBLASAPI), so each definition is compiled for the
// device too, where a function-scope static cannot be initialized dynamically (CUDA 13 rejects it). The device pass
// gets a stub; only the host pass looks the symbol up, once, and forwards.
// (AI Use Disclosure: this fix was written with Claude Code (Anthropic), model Claude Opus 5.5, at the author's direction.)
#ifdef __CUDA_ARCH__
#define OPT_FORWARD(name, ...) return CUBLAS_STATUS_NOT_SUPPORTED
#else
#define OPT_FORWARD(name, ...)                                                                                         \
    static void *f = opt_cublas(name);                                                                                 \
    return opt_call<cublasStatus_t>(f, __VA_ARGS__)
#endif
extern "C" {
OPT_HIDDEN cublasStatus_t cublasCreate_v2(cublasHandle_t *handle) {
    OPT_FORWARD("cublasCreate_v2", handle);
}
OPT_HIDDEN cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
    OPT_FORWARD("cublasDestroy_v2", handle);
}
OPT_HIDDEN cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t stream) {
    OPT_FORWARD("cublasSetStream_v2", handle, stream);
}
OPT_HIDDEN cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const void *alpha,
                            const void *A, cudaDataType Atype, int lda, const void *B, cudaDataType Btype, int ldb, const void *beta, void *C,
                            cudaDataType Ctype, int ldc, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    OPT_FORWARD("cublasGemmEx", handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
}
OPT_HIDDEN cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
                                          const void *alpha, const void *A, cudaDataType Atype, int lda, long long int strideA, const void *B,
                                          cudaDataType Btype, int ldb, long long int strideB, const void *beta, void *C, cudaDataType Ctype, int ldc,
                                          long long int strideC, int batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
    OPT_FORWARD("cublasGemmStridedBatchedEx", handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc,
                                    strideC, batchCount, computeType, algo);
}
}  // extern "C"
#undef OPT_FORWARD
#endif
