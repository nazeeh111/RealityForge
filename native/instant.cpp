// Hindsight mixtures shared by all points in a pose. The optimizer only
// proposes weights. Python recomputes the measured error and the dual bound.
#include <algorithm>
#include <cmath>

namespace {
constexpr int MaxModels = 13, MaxPoints = 96;
void project(int points, int models, const double *e, double *w, double *dual) {
    double x[MaxModels], r[3 * MaxPoints], v[3 * MaxPoints];
    double upper = 1.e200, lower = -1.e200;
    for (int j = 0; j < models; ++j)
        x[j] = 1. / models;
    for (int step = 0; step < 256; ++step) {
        double g[MaxModels];
        for (int j = 0; j < models; ++j)
            g[j] = 0;
        double objective = 0;
        for (int i = 0; i < points; ++i) {
            double norm2 = 0;
            for (int a = 3 * i; a < 3 * i + 3; ++a) {
                double s = 0;
                for (int j = 0; j < models; ++j)
                    s += e[a * models + j] * x[j];
                r[a] = s;
                norm2 += s * s;
            }
            double len = std::sqrt(norm2);
            objective += len;
            double inv = 1. / std::max(1.e-7, len);
            for (int a = 3 * i; a < 3 * i + 3; ++a)
                for (int j = 0; j < models; ++j)
                    g[j] += e[a * models + j] * (inv * r[a]);
        }
        int add = 0, remove = -1;
        for (int j = 0; j < models; ++j) {
            if (g[j] < g[add])
                add = j;
            if (x[j] > 1.e-12 && (remove == -1 || g[j] > g[remove]))
                remove = j;
        }
        if (g[add] > lower) {
            lower = g[add];
            std::copy_n(x, models, dual);
        }
        if (objective < upper) {
            upper = objective;
            std::copy_n(x, models, w);
        }
        if (upper - lower < 1.e-4 * points || add == remove || remove < 0)
            break;
        // Move mass between two vertices. Directional derivative along this
        // segment is nondecreasing, including at a zero residual.
        for (int a = 0; a < 3 * points; ++a)
            v[a] = e[a * models + add] - e[a * models + remove];
        double l = 0, h = x[remove];
        for (int j = 0; j < 28; ++j) {
            const double t = j ? .5 * (l + h) : h;
            double derivative = 0;
            for (int i = 0; i < points; ++i) {
                double p = 0, n2 = 0;
                for (int a = 3 * i; a < 3 * i + 3; ++a) {
                    const double y = r[a] + v[a] * t;
                    p += y * v[a];
                    n2 += y * y;
                }
                derivative += p / std::max(1.e-7, std::sqrt(n2));
            }
            if (derivative > 0)
                h = t;
            else
                l = t;
            if (l == h)
                break;
        }
        x[add] += l;
        x[remove] -= l;
    }
}
} // namespace
extern "C" int rf_instant(int frames, int points, int models, const double *errors, double *out) {
    if (frames < 1 || frames > 3000 || points < 1 || points > MaxPoints || models < 1 ||
        models > MaxModels || !errors || !out)
        return -1;
    for (int i = 0; i < frames; ++i) {
        const double *e = errors + i * points * 3 * models;
        for (int j = 0; j < points * 3 * models; ++j)
            if (!(std::abs(e[j]) <= 1.e5))
                return -2;
        double *w = out + i * models * 2;
        project(points, models, e, w, w + models);
    }
    return 0;
}
