// The CTA order of the block-scaled FP8 GEMMs (kernels_pfmx8w.cu, kernels_pfmx8d.cu), from the shape and the device's L2 and SM count; it
// changes no output bit. A tile is 128 positions x 128 weight rows. order 0: panels of `panel` weight tiles, each over every position tile;
// order 1: panels of position tiles, each over every weight tile.
#pragma once
#include <stdint.h>

// l2: bytes, sms: SMs. n in three sizes (<= 4096 as 2048, <= 11585 as 8192, else 16384). An operand stays in L2 between its uses when it takes
// at most 6/10 of it. The default is order 0 in panels of 8, and
//   k < 2048 (short products, bound by writing the outputs): inputs that stay in L2 under weights that do not, the smallest panel
//     (1, 2, 4, 8) whose tiles over the positions give every SM one;
//   k >= 2048, weights that stay in L2: order 1 in panels of 1;
//   k >= 2048, weights that do not: order 1 in panels of 8 when it reads a tenth less than order 0 (the operand a panel holds once, the
//     other once a panel; the inputs once if they stay in L2).
inline void pf_raster_rule(int64_t l2, int sms, int rows, int k, int ldx, int n, int &order, int &panel) {
    const int64_t nn = n <= 4096 ? 2048 : n <= 11585 ? 8192 : 16384, fit = l2 / 10 * 6, w = (int64_t)rows * k, x = nn * k;
    const int64_t ntw = (rows + 127) / 128, ntp = nn / 128;
    order = 0, panel = 8;
    if (k < 2048) {
        if (w > fit && x <= fit)
            for (panel = 1; panel < 8 && panel * ntp < sms;) panel *= 2;
    } else if (w <= fit) {
        order = 1, panel = 1;
    } else {
        const int64_t r0 = w + (x <= fit ? nn * ldx : x * ((ntw + 7) / 8)), r1 = nn * ldx + w * ((ntp + 7) / 8);
        if (r1 * 10 < r0 * 9) order = 1;
    }
}

// The device's L2 bytes and SMs, read once (the engine runs on one device); 0 and 1 when the runtime does not say.
inline int64_t pf_raster_l2() {
    static const int64_t v = [] {
        int d = 0, b = 0;
        if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&b, cudaDevAttrL2CacheSize, d) != cudaSuccess || b < 0) cudaGetLastError(), b = 0;
        return (int64_t)b;
    }();
    return v;
}
inline int pf_raster_sms() {
    static const int v = [] {
        int d = 0, b = 0;
        if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&b, cudaDevAttrMultiProcessorCount, d) != cudaSuccess || b <= 0) cudaGetLastError(), b = 1;
        return b;
    }();
    return v;
}
inline void pf_raster_for(int rows, int k, int ldx, int n, int &order, int &panel) { pf_raster_rule(pf_raster_l2(), pf_raster_sms(), rows, k, ldx, n, order, panel); }
