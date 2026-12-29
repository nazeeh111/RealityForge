// Track two user-selected endpoint features without assuming any color.
//
// Motion between consecutive frames is small. Align a reference patch
// under translation on a coarse grid, refine with small rotations, and
// check reverse consistency. A click replaces both current location and
// local appearance on the next update. Do not infer a hidden endpoint.
#if defined(__wasm__)
extern "C" {
__attribute__((import_module("math"), import_name("sin"))) double patch_sin(double);
__attribute__((import_module("math"), import_name("cos"))) double patch_cos(double);
}
#else
#include <cmath>
#define patch_cos std::cos
#define patch_sin std::sin
#endif
namespace {
using Gray = unsigned char;
struct P {
    double x, y;
    P operator+(P q) const { return {x + q.x, y + q.y}; }
    P operator-(P q) const { return {x - q.x, y - q.y}; }
    P operator*(double w) const { return {x * w, y * w}; }
    double norm2() const { return x * x + y * y; }
};
double minv(double a, double b) {
    return a < b ? a : b;
}
double maxv(double a, double b) {
    return a > b ? a : b;
}
double clip(double x, double a, double b) {
    return minv(maxv(x, a), b);
}
P unit(int j) {
    constexpr double v[8][2] = {
        {1., 0.},  {.70710678, .70710678},   {0., 1.},  {-.70710678, .70710678},
        {-1., 0.}, {-.70710678, -.70710678}, {0., -1.}, {.70710678, -.70710678}};
    return {v[j][0], v[j][1]};
}
struct Image {
    int w, h;
    const Gray *p;
    bool inside(P c, double margin) const {
        return c.x >= margin && c.y >= margin && c.x < w - margin - 1. && c.y < h - margin - 1.;
    }
    double at(P c) const {
        // Called with in-frame samples including the bilinear margin.
        int i = int(c.x), j = int(c.y);
        double a = c.x - i, b = c.y - j;
        const Gray *d = p + j * w + i;
        return ((1. - a) * d[0] + a * d[1]) * (1. - b) + ((1. - a) * d[w] + a * d[w + 1]) * b;
    }
};
constexpr int Max = 107;
struct Patch {
    int n = 0;
    P offsets[Max];
    double amplitude[Max], deviation = 0., radius = 0.;
    void build(const Image &im, P c, double r, double angle, bool sparse) {
        radius = r;
        n = 0;
        const double cs = patch_cos(angle), sn = patch_sin(angle);
        double ss = 0., mean = 0.;
        auto push = [&](P p) {
            amplitude[n] = im.at(c + p);
            mean += amplitude[n];
            ss += amplitude[n] * amplitude[n];
            offsets[n++] = {cs * p.x - sn * p.y, sn * p.x + cs * p.y};
        };
        push({0., 0.});
        for (int k = 0; k < (sparse ? 4 : 6); k++) {
            const double s = (sparse ? (.18 + .265 * k) : (.14 + .17 * k)) * r;
            for (int j = 0; j < 8; j++) {
                const P u = unit(j);
                push(u * s);
                if (!sparse) {
                    P a = u + unit((j + 1) % 8);
                    push(a * (s * .541196100146197));
                }
            }
        }
        mean /= n;
        deviation = __builtin_sqrt(maxv(0., ss / n - mean * mean));
        const double factor = 1. / (n * maxv(1.e-12, deviation));
        for (int i = 0; i < n; i++)
            amplitude[i] = (amplitude[i] - mean) * factor;
    }
    double correlation(const Image &im, P at) const {
        if (!im.inside(at, radius + 1.))
            return -2.;
        double sum = 0., sum2 = 0., score = 0.;
        for (int i = 0; i < n; i++) {
            const double a = im.at(at + offsets[i]);
            sum += a;
            sum2 += a * a;
            score += amplitude[i] * a;
        }
        sum /= n;
        return score / __builtin_sqrt(maxv(25., sum2 / n - sum * sum));
    }
};
struct Match {
    P p;
    double loss, score;
};
struct Answer {
    P p;
    double score, margin, roundtrip, texture;
    int flag;
};

double weight(double score, P p, P target, double radius) {
    return score - .20 * (p - target).norm2() / (radius * radius);
}
Match refine(const Image &prev, const Image &now, P p, P start, P target, double radius,
             double window, int extra) {
    Patch patch;
    Match best{start, 3., -2.};
    for (int k = -2; k <= 2; k++) {
        patch.build(prev, p, radius, k * .14, false);
        for (int i = -extra; i <= extra; i++)
            for (int j = -extra; j <= extra; j++) {
                P q = start + P{double(i), double(j)};
                const double score = patch.correlation(now, q);
                const double loss = -weight(score, q, target, window);
                if (loss < best.loss)
                    best = {q, loss, score};
            }
    }
    if (!now.inside(best.p, radius + 1.))
        return best;
    const P current = best.p;
    for (int k = -2; k <= 2; k++) {
        patch.build(prev, p, radius, k * .14, false);
        for (int i = -2; i <= 2; i++)
            for (int j = -2; j <= 2; j++) {
                P q = current + P{.25 * i, .25 * j};
                const double score = patch.correlation(now, q);
                const double loss = -weight(score, q, target, window);
                if (loss < best.loss)
                    best = {q, loss, score};
            }
    }
    return best;
}

Answer track(const Image &prev, const Image &now, P center, P target, double radius,
             double window) {
    Answer out = {center, 0., 0., 0., 0., 1};
    if (!prev.inside(center, radius + 1.))
        return out;
    Patch coarse;
    coarse.build(prev, center, radius, 0., true);
    out.texture = coarse.deviation;
    if (out.texture < 8.) {
        out.flag = 2;
        return out;
    }
    const int stride = int(clip(radius * .14 + .5, 2., 6.));
    const int count = int(window / stride) + 1;
    // Keep a candidate per spatial bin, so nearby maxima do not fill
    // every slot with the same match.
    Match bins[64];
    for (auto &cell : bins)
        cell = {target, 3., -2.};
    Match best = bins[0];
    for (int i = -count; i <= count; i++)
        for (int j = -count; j <= count; j++) {
            const P d = {double(i * stride), double(j * stride)}, p = target + d;
            if (d.norm2() > window * window)
                continue;
            const double score = coarse.correlation(now, p),
                         loss = -weight(score, p, target, window);
            const int index =
                8 * ((i + count) * 8 / (2 * count + 1)) + (j + count) * 8 / (2 * count + 1);
            if (loss < bins[index].loss)
                bins[index] = {p, loss, score};
            if (loss < best.loss)
                best = {p, loss, score};
        }
    if (best.score < .25) {
        out.flag = 3;
        return out;
    }
    const Match picked = refine(prev, now, center, best.p, target, radius, window, stride + 1);
    if (!now.inside(picked.p, radius + 1.)) {
        out.flag = 4;
        return out;
    }
    double second = -1.;
    for (const auto &m : bins)
        if ((m.p - picked.p).norm2() > radius * radius * 1.44)
            second = maxv(second, -m.loss);
    const Match reverse = refine(now, prev, picked.p, center, center, radius, window, 3);
    out.p = picked.p;
    out.score = picked.score;
    out.margin = -picked.loss - second;
    out.roundtrip = __builtin_sqrt((reverse.p - center).norm2());
    out.flag = (picked.score < .58 || reverse.score < .54) ? 5
               : out.margin < .075                         ? 6
               : out.roundtrip > 1.8                       ? 7
                                                           : 0;
    return out;
}
} // namespace

extern "C" int rf_patch(int w, int h, const Gray *prev, const Gray *now, int count,
                        const double *in, double *out) {
    if (!prev || !now || !in || !out || w < 64 || h < 64 || w > 1920 || h > 1920 || count < 1 ||
        count > 16)
        return 1;
    for (int i = 0; i < count; i++) {
        const double *a = in + 6 * i;
        const P center{a[0], a[1]}, pred{a[2], a[3]};
        if (!(center.x >= 0. && center.x < w && center.y >= 0. && center.y < h && pred.x >= 0. &&
              pred.x < w && pred.y >= 0. && pred.y < h && a[4] >= 5. && a[4] <= 65. &&
              a[5] >= a[4] && a[5] <= 192.))
            return 2;
        const Answer q = track({w, h, prev}, {w, h, now}, center, pred, a[4], a[5]);
        double *b = out + 7 * i;
        b[0] = q.p.x;
        b[1] = q.p.y;
        b[2] = q.score;
        b[3] = q.margin;
        b[4] = q.roundtrip;
        b[5] = q.texture;
        b[6] = q.flag;
    }
    return 0;
}
