// Independent frames of the five Jacobi sweeps in forge/projection.py.
// No temporal filtering. The caller owns the writable trajectory buffer.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

extern "C" int rf_project_batch(int frames, int n, const std::int32_t *spans, const double *rest,
                                const double *fixed, double *output) {
    constexpr int limit = 96;
    if (n < 3 || n > limit || frames < 3 || frames > 20000 || !spans || !rest || !fixed || !output)
        return -1;
    std::array<int, limit> degree{};
    std::array<double, limit> mobile{};
    for (int i = 0; i < n; ++i) {
        if (fixed[i] != 0. && fixed[i] != 1.)
            return -2;
        mobile[i] = 1. - fixed[i];
    }
    std::array<double, limit> divisor{};
    for (int j = 0; j < n - 1; ++j) {
        int a = spans[2 * j], b = spans[2 * j + 1];
        if (a < 0 || a >= n || b < 0 || b >= n || a == b || !(rest[j] > 0.) ||
            !std::isfinite(rest[j]))
            return -3;
        ++degree[a];
        ++degree[b];
        divisor[j] = std::max(1., mobile[a] + mobile[b]);
    }
    std::array<double, limit> scale{};
    for (int i = 0; i < n; ++i) {
        if (!degree[i])
            return -4;
        scale[i] = mobile[i] / degree[i];
    }
    for (int frame = 2; frame < frames; ++frame) {
        double *p = output + frame * n * 3;
        for (int it = 0; it < 5; ++it) {
            double delta[limit * 3];
            std::fill_n(delta, 3 * n, 0.);
            for (int j = 0; j < n - 1; ++j) {
                int a = 3 * spans[2 * j], b = 3 * spans[2 * j + 1];
                double x = p[b] - p[a], y = p[b + 1] - p[a + 1], z = p[b + 2] - p[a + 2];
                double d = std::max(1.e-8, std::sqrt(x * x + y * y + z * z));
                double u = (1. - rest[j] / d) / divisor[j];
                for (int k = 0; k < 3; ++k) {
                    double v = (p[b + k] - p[a + k]) * u;
                    delta[a + k] += v;
                    delta[b + k] -= v;
                }
            }
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < 3; ++k)
                    p[3 * i + k] += (0.9 * delta[3 * i + k]) * scale[i];
        }
    }
    return 0;
}
