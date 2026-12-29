// First-frame curve candidates from ordinary luminance, two socket centers
// and an optional interior waypoint. No trajectory or length template.
#if !defined(__wasm__)
#include <cmath>
#include <new>
#else
inline void *operator new(__SIZE_TYPE__, void *p) noexcept {
    return p;
}
#endif

namespace {
using Byte = unsigned char;
constexpr int Grid = 296, Max = Grid * Grid, Directions = 8, States = Max * Directions;
constexpr int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1}, dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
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
int clamp(int x, int a, int b) {
    return x < a ? a : x > b ? b : x;
}
P at(const double *v, int i) {
    return {v[2 * i], v[2 * i + 1]};
}

// The caller supplies all scratch space so independent calls may run in
// parallel. Node number is (cell, incoming direction).
struct Store {
    float dist[States], value[States], costs[Max];
    int pred[States], queue[States], position[States], count;
    int chain[Max];
    P original[Max], smooth[Max];
    bool before(int s, int t) const { return value[s] == value[t] ? s < t : value[s] < value[t]; }
    void push(int s) {
        int i = position[s];
        if (i < 0)
            i = count++;
        while (i > 0) {
            int k = (i - 1) / 2, other = queue[k];
            if (!before(s, other))
                break;
            queue[i] = other;
            position[other] = i;
            i = k;
        }
        queue[i] = s;
        position[s] = i;
    }
    int pop() {
        const int answer = queue[0];
        position[answer] = -2;
        int last = queue[--count];
        if (!count)
            return answer;
        int i = 0;
        while (true) {
            int j = i * 2 + 1;
            if (j >= count)
                break;
            if (j + 1 < count && before(queue[j + 1], queue[j]))
                j++;
            if (!before(queue[j], last))
                break;
            queue[i] = queue[j];
            position[queue[j]] = i;
            i = j;
        }
        queue[i] = last;
        position[last] = i;
        return answer;
    }
};
struct Lens {
    int w, h, n, m;
    double rx, ry, axis, level, radius;
    const Byte *image;
    const double *pins;
    int count;
    P center(int index) const {
        return {((index % n) + .5) * rx - .5, ((index / n) + .5) * ry - .5};
    }
    int index(P p) const {
        return clamp(int((p.y + .5) / ry), 0, m - 1) * n + clamp(int((p.x + .5) / rx), 0, n - 1);
    }
    double gap(P p, P q) const {
        const P d = p - q;
        return P{d.x, d.y * axis}.norm();
    }
    bool fixture(P a) const {
        for (int k = 0; k < count; k++) {
            P d = at(pins, k) - a;
            if (__builtin_fabs(d.x) <= radius && __builtin_fabs(d.y) * axis <= radius)
                return true;
        }
        return false;
    }
    void costs(Store &s, int invert, const double *avoid) const {
        for (int i = 0; i < n * m; i++) {
            P p = center(i);
            // Preserve thin high-contrast strokes under spatial subsampling.
            int a = clamp(int((i % n) * rx), 0, w - 1), b = clamp(int((i / n) * ry), 0, h - 1);
            int stopx = clamp(int((i % n + 1) * rx + .5), a + 1, w);
            int stopy = clamp(int((i / n + 1) * ry + .5), b + 1, h);
            int shade = 255;
            for (int y = b; y < stopy; y++)
                for (int x = a; x < stopx; x++) {
                    const int g = image[y * w + x], v = invert ? 255 - g : g;
                    if (v < shade)
                        shade = v;
                }
            const double score = low(1., high(0., (level - shade) / 100.));
            s.costs[i] = float(fixture(p) ? .60 : .16 + 1.2 * (1. - score) * (1. - score));
        }
        // A second pass may discourage one solution, without pretending
        // it was observed. Do not discourage the two imposed endpoints.
        if (avoid)
            for (int i = 1; i < 14; i++) {
                P a = at(avoid, i), b = at(avoid, i + 1);
                for (int k = 0; k < 24; k++) {
                    int cell = index(a + (b - a) * (k / 24.));
                    for (int j = -2; j <= 2; j++)
                        for (int l = -2; l <= 2; l++) {
                            int x = cell % n + l, y = cell / n + j;
                            if (x >= 0 && x < n && y >= 0 && y < m) {
                                int v = y * n + x;
                                s.costs[v] = float(high(s.costs[v], .74));
                            }
                        }
                }
            }
    }

    int route(Store &s, P a, P b, double bend, int first, int offset) const {
        for (int i = 0; i < n * m * Directions; i++) {
            s.dist[i] = 1.e30f;
            s.position[i] = -1;
        }
        int from = index(a), goal = index(b);
        if (from == goal)
            return -1;
        s.count = 0;
        for (int k = 0; k < 8; k++) {
            int j = from * 8 + k;
            s.dist[j] = s.value[j] = 0.;
            s.pred[j] = -1;
            s.push(j);
        }
        double step[8];
        for (int d = 0; d < 8; d++)
            step[d] = P{dx[d] * rx, dy[d] * ry * axis}.norm() / rx;
        int end = -1;
        const P dest = center(goal);
        while (s.count) {
            int active = s.pop(), cell = active / 8;
            if (cell == goal) {
                end = active;
                break;
            }
            for (int h = -2; h <= 2; h++) {
                const int d = (active + h + 8) % 8;
                const int x = cell % n + dx[d], y = cell / n + dy[d];
                if (x < 0 || x >= n || y < 0 || y >= m)
                    continue;
                const int next = y * n + x, id = next * 8 + d;
                if (s.position[id] == -2)
                    continue;
                const float v = float(s.dist[active] + step[d] * s.costs[next] + bend * h * h);
                if (v >= s.dist[id])
                    continue;
                s.dist[id] = v;
                s.value[id] = float(v + .155 * gap(center(next), dest) / rx);
                s.pred[id] = active;
                s.push(id);
            }
        }
        if (end < 0)
            return -2;
        int steps = 0;
        for (int j = end; j >= 0; j = s.pred[j]) {
            if (steps + offset + 1 >= Max)
                return -3;
            s.chain[steps++] = j / 8;
        }
        if (steps < 2)
            return -4;
        int pos = offset;
        if (first)
            s.original[pos++] = a;
        for (int k = steps - 2; k > 0; k--)
            s.original[pos++] = center(s.chain[k]);
        s.original[pos++] = b;
        return pos;
    }

    void sample(Store &s, int len, double *out) const {
        double total = 0.;
        for (int j = 0; j < len; j++) {
            P avg{0., 0.};
            for (int k = -2; k <= 2; k++)
                avg = avg + s.original[clamp(j + k, 0, len - 1)] *
                                ((3. - __builtin_fabs(double(k))) / 9.);
            s.smooth[j] = (j == 0 || j == len - 1) ? s.original[j] : avg;
            if (j)
                total += gap(s.smooth[j], s.smooth[j - 1]);
        }
        int j = 0;
        double consumed = 0.;
        for (int i = 0; i <= 15; i++) {
            const double target = total * i / 15.;
            while (j + 2 < len && target > consumed + gap(s.smooth[j], s.smooth[j + 1])) {
                consumed += gap(s.smooth[j], s.smooth[j + 1]);
                j++;
            }
            P a = s.smooth[j], b = s.smooth[j + 1];
            P v = a + (b - a) * low(1., high(0., (target - consumed) / high(1.e-12, gap(a, b))));
            if (i == 0)
                v = s.original[0];
            if (i == 15)
                v = s.original[len - 1];
            out[2 * i] = v.x;
            out[2 * i + 1] = v.y;
        }
        double visual = 0., observations = 0.;
        for (int i = 1; i + 1 < len; i++) {
            P v = s.smooth[i];
            if (fixture(v))
                continue;
            visual += high(0., 1. - (s.costs[index(v)] - .16) / 1.2);
            observations++;
        }
        out[32] = total;
        out[33] = visual / high(1., observations);
        out[34] = observations / len;
    }
};
} // namespace

extern "C" int rf_trace_bytes() {
    return int(sizeof(Store));
}
extern "C" int rf_trace(int width, int height, const unsigned char *image, int sockets,
                        const double *pins, const double *coords, int flip, int waypoint,
                        int avoid, const double *old, const double *controls, double *output,
                        void *workspace) {
    if (width < 32 || height < 32 || width > 4096 || height > 4096 || !image || sockets < 0 ||
        sockets > 8 || !pins || !coords || !controls || !output || !workspace || flip < 0 ||
        flip > 1 || waypoint < 0 || waypoint > 1 || avoid < 0 || avoid > 1 || (avoid && !old))
        return 1;
    const int n = clamp(int(double(width) / high(width, height) * Grid + .5), 2, width);
    const int m = clamp(int(double(height) / high(width, height) * Grid + .5), 2, height);
    const double axis = controls[0], brightness = controls[1], cover = controls[2],
                 curvature = controls[3];
    if (!(axis > .1 && axis < 10. && brightness > 0. && brightness <= 255. && cover >= 0. &&
          cover <= width && curvature >= 0. && curvature <= 10.))
        return 2;
    for (int k = 0; k < 2 + waypoint; k++) {
        const P p = at(coords, k);
        if (!(p.x >= 0 && p.x < width && p.y >= 0 && p.y < height))
            return 3;
    }
    if (avoid)
        for (int j = 0; j < 32; j++)
            if (!(__builtin_fabs(old[j]) < 10000.))
                return 4;
    Lens lens = {
        width, height, n,    m,      double(width) / n, double(height) / m, axis, brightness,
        cover, image,  pins, sockets};
    Store &s = *new (workspace) Store;
    lens.costs(s, flip, avoid ? old : nullptr);
    const P start = at(coords, 0), finish = at(coords, 1);
    int length;
    if (waypoint) {
        P mid = at(coords, 2);
        length = lens.route(s, start, mid, curvature, 1, 0);
        if (length < 0)
            return 5;
        length = lens.route(s, mid, finish, curvature, 0, length);
    } else
        length = lens.route(s, start, finish, curvature, 1, 0);
    if (length < 0)
        return 5;
    lens.sample(s, length, output);
    return 0;
}
