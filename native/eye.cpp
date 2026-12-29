// First-frame acquisition and local fixture tracking on a planar cable rig.
// Coordinates are pixels. No marker trajectories or outcome arrays at the ABI.
#if defined(__wasm__)
extern "C" __attribute__((import_module("math"), import_name("exp"))) double eye_exp(double);
#else
#include <cmath>
static double eye_exp(double x) {
    return std::exp(x);
}
#endif

namespace {
struct P {
    double x, y;
    P operator+(P v) const { return {x + v.x, y + v.y}; }
    P operator-(P v) const { return {x - v.x, y - v.y}; }
    P operator*(double v) const { return {x * v, y * v}; }
    double norm() const { return __builtin_sqrt(x * x + y * y); }
};
double low(double a, double b) {
    return a < b ? a : b;
}
double high(double a, double b) {
    return a > b ? a : b;
}
double clamp(double x, double a, double b) {
    return low(b, high(x, a));
}
using Gray = unsigned char;
constexpr int Ring = 16;
constexpr P unit[Ring] = {
    {1., 0.},  {.92387953, .38268343},   {.70710678, .70710678},   {.38268343, .92387953},
    {0., 1.},  {-.38268343, .92387953},  {-.70710678, .70710678},  {-.92387953, .38268343},
    {-1., 0.}, {-.92387953, -.38268343}, {-.70710678, -.70710678}, {-.38268343, -.92387953},
    {0., -1.}, {.38268343, -.92387953},  {.70710678, -.70710678},  {.92387953, -.38268343}};
struct Mark {
    P pixel;
    double score;
    double local;
};
struct Optics {
    int w, h;
    double sx, sy;
    const Gray *data;
    double gray(P v) const {
        const double x = clamp(v.x, 0., w - 1.01), y = clamp(v.y, 0., h - 1.01);
        int i = int(x), j = int(y);
        const Gray *p = data + j * w + i;
        double dx = x - i, dy = y - j;
        return (p[0] * (1 - dx) + p[1] * dx) * (1 - dy) + (p[w] * (1 - dx) + p[w + 1] * dx) * dy;
    }
    P scaled(P p) const { return {p.x * sx, p.y * sy}; }
    double contrast(P p, int stride = 1) const {
        double out = 0., in = 0.;
        for (int i = 0; i < Ring; i += stride) {
            P d = scaled(unit[i]);
            out += low(gray(p + d * 9.2), 175.);
            in += gray(p + d * 3.5);
        }
        return (out - .8 * in) * stride / Ring - .2 * gray(p);
    }
    double plate(P p) const {
        // A dark rectangular rim on four sides of a light instrument.
        // The socket need not be centered in its plate.
        double rim = 0.;
        for (int side = 0; side < 4; side++) {
            double darkest = 255.;
            for (int shift = 56; shift <= 101; shift += 2) {
                double v = 0.;
                for (int j = -4; j <= 4; j++) {
                    const double q = shift * (side % 2 == 1 ? -1. : 1.);
                    P delta = side < 2 ? P{j * 13., q} : P{q, j * 13.};
                    v += gray(p + scaled(delta));
                }
                darkest = low(darkest, v / 9.);
            }
            rim += high(0., 140. - darkest);
        }
        return rim * .25;
    }
    Mark peak(P p, double radius, double penalty) const {
        Mark m = {p, -1.e8, -1.e8};
        int rx = int(sx * radius + .5), ry = int(sy * radius + .5);
        for (int y = -ry; y <= ry; y += 2)
            for (int x = -rx; x <= rx; x += 2) {
                P a = p + P{double(x), double(y)};
                if (a.x < 10 * sx || a.y < 10 * sy || a.x > w - 10 * sx || a.y > h - 10 * sy)
                    continue;
                if (gray(a) > 134.)
                    continue;
                const double signal = contrast(a, 2);
                double weight = signal - penalty * ((x / sx) * (x / sx) + (y / sy) * (y / sy));
                if (weight > m.score)
                    m = {a, weight, signal};
            }
        if (m.score < -1.e6)
            return m;
        const P center = m.pixel;
        P average{0., 0.};
        double norm = 0., highest = -1.e8;
        for (int j = -5; j <= 5; j++)
            for (int i = -6; i <= 6; i++) {
                P a = center + scaled({i * .6, j * .75});
                double signal = contrast(a);
                P d = a - p;
                double weight =
                    signal - penalty * ((d.x / sx) * (d.x / sx) + (d.y / sy) * (d.y / sy));
                if (weight > highest) {
                    m = {a, weight, signal};
                    highest = weight;
                }
                double z = eye_exp((weight - 110.) / 8.);
                average = average + a * z;
                norm += z;
            }
        if (norm > 1.e-12)
            m.pixel = average * (1. / norm);
        return m;
    }
};

int detect(const Optics &img, Mark *result) {
    // Start from strong local extrema in the whole opening image.
    Mark pool[96];
    int n = 0;
    for (int j = int(41 * img.sy); j < img.h - int(41 * img.sy); j += 2)
        for (int i = int(46 * img.sx); i < img.w - int(46 * img.sx); i += 2) {
            if (img.data[j * img.w + i] > 90)
                continue;
            const P p = {double(i), double(j)};
            const double q = img.contrast(p, 2);
            if (q < 45)
                continue;
            int found = -1, worst = 0;
            for (int k = 0; k < n; k++) {
                if ((p - pool[k].pixel).norm() < 10 * img.sx)
                    found = k;
                if (pool[k].score < pool[worst].score)
                    worst = k;
            }
            if (found < 0 && n < 96) {
                pool[n++] = {p, q, q};
                continue;
            }
            if (found < 0)
                found = worst;
            if (pool[found].score < q)
                pool[found] = {p, q, q};
        }
    for (int j = 0; j < n; j++) {
        pool[j] = img.peak(pool[j].pixel, 5., 0.);
        pool[j].score = pool[j].local + 1.25 * img.plate(pool[j].pixel);
    }
    int cnt = 0;
    for (int i = 0; i < 5 && i < n; i++) {
        int index = -1;
        double top = 0;
        for (int j = 0; j < n; j++) {
            if (pool[j].score > top) {
                top = pool[j].score;
                index = j;
            }
        }
        if (top < 80.)
            break;
        const Mark m = pool[index];
        result[cnt++] = m;
        for (int j = 0; j < n; j++) {
            P d = pool[j].pixel - m.pixel;
            if (__builtin_fabs(d.x) < 93 * img.sx && __builtin_fabs(d.y) < 95 * img.sy)
                pool[j].score = -1.;
        }
    }
    return cnt;
}
} // namespace

extern "C" int rf_eye(int width, int height, const unsigned char *sample, int count,
                      const double *pred, double *dest) {
    if (width < 80 || height < 60 || width > 4096 || height > 4096 || !sample || !dest ||
        count < 0 || count > 5 || (count > 0 && !pred))
        return -1;
    Optics img{width, height, 1.056 * width / 1330., .600 * height / 1000., sample};
    Mark markers[5];
    int found = 0;
    if (count) {
        for (int k = 0; k < count; k++) {
            const double *p = pred + k * 3;
            if (!(p[0] >= 0. && p[0] < width && p[1] >= 0. && p[1] < height && p[2] >= 3. &&
                  p[2] <= 50.))
                return -2;
            markers[k] = img.peak({p[0], p[1]}, p[2], .052);
        }
        found = count;
    } else
        found = detect(img, markers);
    for (int i = 0; i < found; i++) {
        dest[4 * i] = markers[i].pixel.x;
        dest[4 * i + 1] = markers[i].pixel.y;
        dest[4 * i + 2] = markers[i].local;
        dest[4 * i + 3] = markers[i].score;
    }
    return found;
}

namespace {
struct Axis {
    double pos;
    double quality;
};
Axis border(const Optics &img, P guess, bool xaxis) {
    // Marginalize over the other axis. Compare the two opposite rims
    // jointly so a dark corner cannot move the estimated plate center.
    const double unit = xaxis ? img.sx : img.sy;
    double sample[305];
    const int begin = -152, end = 152;
    for (int offset = begin; offset <= end; offset++) {
        double s = 0.;
        for (int j = -6; j <= 6; j++) {
            const double disp = j * 6.;
            const P v = xaxis ? P{double(offset), disp} : P{disp, double(offset)};
            s += high(0., low(140., 154. - img.gray(guess + img.scaled(v))));
        }
        sample[offset - begin] = s / 13.;
    }
    double best = -1.e6;
    Axis a = {xaxis ? guess.x : guess.y, 0.};
    for (int move = -58; move <= 58; move++) {
        for (int radius = 68; radius <= 81; radius++) {
            const double p = sample[move - radius - begin], q = sample[move + radius - begin];
            const double weight = low(p, q) * .6 + .2 * (p + q) -
                                  .35 * (radius - 74) * (radius - 74) - .004 * move * move;
            if (weight > best) {
                best = weight;
                a = {(xaxis ? guess.x : guess.y) + move * unit, low(p, q)};
            }
        }
    }
    return a;
}
} // namespace

extern "C" int rf_board_head(int width, int height, const unsigned char *pixels, int count,
                             const double *predicted, double *result) {
    if (width < 128 || width > 4096 || height < 96 || height > 4096 || !pixels || !predicted ||
        !result || count < 1 || count > 5)
        return -1;
    const Optics img{width, height, 1.056 * width / 1330., .600 * height / 1000., pixels};
    const P center{width * .5, height * .5};
    for (int i = 0; i < count; i++) {
        P guess = {predicted[2 * i], predicted[2 * i + 1]};
        if (!(guess.x >= 0 && guess.x < width && guess.y >= 0 && guess.y < height))
            return -2;
        const P plate = center + (guess - center) * (1. / 1.034);
        const Axis x = border(img, plate, true);
        const Axis y = border(img, {x.pos, plate.y}, false);
        const P target = center + (P{x.pos, y.pos} - center) * 1.034;
        const double quality = low(x.quality, y.quality);
        const Mark response = img.peak(quality >= 45. ? target : guess,
                                       quality >= 45. ? 16. : 30., quality >= 45. ? .125 : .035);
        const P shift = response.pixel - target;
        const double error = P{shift.x / img.sx, shift.y / img.sy}.norm();
        const bool valid = response.local > 41. && (quality < 45. || error < 16.);
        const P answer = valid ? response.pixel : (quality >= 45. ? target : guess);
        result[6 * i] = answer.x;
        result[6 * i + 1] = answer.y;
        result[6 * i + 2] = response.local;
        result[6 * i + 3] = quality;
        result[6 * i + 4] = error;
        result[6 * i + 5] = valid ? 1. : 0.;
    }
    return count;
}

namespace {
int classify(const unsigned char *p) {
    int red = p[0], green = p[1], blue = p[2];
    if (red >= 100 && red - green > 48 && red - blue > 45)
        return 1;
    if (blue >= 90 && blue - red > 44 && blue - green > 22)
        return 2;
    return 0;
}
} // namespace
// Find two compact, saturated end tags. Refuse to substitute an inferred
// location after occlusion. The caller decides whether to stop or repair.
extern "C" int rf_pair(int w, int h, const unsigned char *rgba, const double *prior, int use,
                       double *result, unsigned int *queue, unsigned char *mask) {
    if (w < 32 || h < 32 || w > 1920 || h > 1920 || !rgba || !result || !queue || !mask ||
        (use != 0 && use != 1) || (use && !prior))
        return 1;
    const int size = w * h;
    if (use)
        for (int i = 0; i < 4; i++)
            if (!(__builtin_fabs(prior[i]) < 2. * high(w, h)))
                return 1;
    // Bound further reads around the previous predicted fixture, so that
    // a distracting marker on another object cannot silently take its name.
    const double radius = high(24., high(w, h) * .19);
    double best[2] = {0., 0.}, other[2] = {0., 0.};
    for (int j = 0; j < 10; j++)
        result[j] = 0.;
    for (int k = 0; k < size; k++)
        mask[k] = 0;
    for (int c = 0; c < 2; c++) {
        const double a = use ? prior[c * 2] : 0., b = use ? prior[c * 2 + 1] : 0.;
        const int x0 = use ? clamp(int(a - radius), 0, w) : 0,
                  x1 = use ? clamp(int(a + radius) + 1, 0, w) : w;
        const int y0 = use ? clamp(int(b - radius), 0, h) : 0,
                  y1 = use ? clamp(int(b + radius) + 1, 0, h) : h;
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++) {
                int i = w * y + x;
                if (classify(rgba + 4 * i) == c + 1)
                    mask[i] = Gray(c + 1);
            }
    }
    for (int j = 0; j < size; j++) {
        if (!mask[j])
            continue;
        const Gray tag = mask[j];
        const int c = tag - 1;
        int end = 1, x0 = w, x1 = 0, y0 = h, y1 = 0;
        double sx = 0., sy = 0.;
        mask[j] = 0;
        queue[0] = j;
        for (int seq = 0; seq < end; seq++) {
            int k = queue[seq], x = k % w, y = k / w;
            sx += x;
            sy += y;
            if (x < x0)
                x0 = x;
            if (x > x1)
                x1 = x;
            if (y < y0)
                y0 = y;
            if (y > y1)
                y1 = y;
            for (int d = 0; d < 4; d++) {
                int u = x + (d == 0) - (d == 1), v = y + (d == 2) - (d == 3);
                if (u < 0 || v < 0 || u >= w || v >= h)
                    continue;
                int p = v * w + u;
                if (mask[p] == tag) {
                    mask[p] = 0;
                    queue[end++] = p;
                }
            }
        }
        const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
        const double ratio = double(end) / (bw * bh);
        // Targets should be compact disks, not clothing or colored borders.
        if (end < 9 || end > .035 * size || ratio < .40 || low(bw, bh) < .48 * high(bw, bh))
            continue;
        const double u = sx / end, v = sy / end;
        double score = double(end) * ratio * low(bw, bh) / high(bw, bh);
        if (use) {
            const double d = P{u - prior[2 * c], v - prior[2 * c + 1]}.norm();
            if (d > radius)
                continue;
            score *= eye_exp(-4. * d * d / (radius * radius));
        }
        if (score > best[c]) {
            other[c] = best[c];
            best[c] = score;
            result[c * 5] = u;
            result[c * 5 + 1] = v;
            result[c * 5 + 2] = end;
            result[c * 5 + 3] = low(low(x0, w - 1 - x1), low(y0, h - 1 - y1));
        } else if (score > other[c])
            other[c] = score;
    }
    int flags = 0;
    for (int c = 0; c < 2; c++) {
        result[5 * c + 4] = other[c] / high(.01, best[c]);
        if (best[c] < 3. || other[c] > .66 * best[c] || result[5 * c + 3] < 1.)
            flags |= 1 << (c + 1);
    }
    return flags;
}
