// Incremental bending about a measured loaded pose. The active span runs from
// marker m to the terminal pair. A step uses the three prescribed XYZ values
// at that tick, never a later command. SI lengths, dimensionless penalties.
// See docs/regrasp.md. This is a quasi-static law with no inertial response.
#if defined(__wasm__)
extern "C" {
__attribute__((import_module("math"), import_name("atan2"))) double rf_atan(double, double);
__attribute__((import_module("math"), import_name("sin"))) double rf_sin(double);
__attribute__((import_module("math"), import_name("cos"))) double rf_cos(double);
}
#else
#include <cmath>
namespace {
double rf_atan(double y, double x) { return std::atan2(y, x); }
double rf_cos(double x) { return std::cos(x); }
double rf_sin(double x) { return std::sin(x); }
} // namespace
#endif

namespace {
constexpr int N = 32, Points = 64;
struct V {
    double x, y, z;
    V operator+(V a) const { return {x + a.x, y + a.y, z + a.z}; }
    V operator-(V a) const { return {x - a.x, y - a.y, z - a.z}; }
    V operator*(double f) const { return {x * f, y * f, z * f}; }
    double dot(V a) const { return x * a.x + y * a.y + z * a.z; }
    double sq() const { return dot(*this); }
    double norm() const { return __builtin_sqrt(sq()); }
    V cross(V a) const { return {y * a.z - z * a.y, z * a.x - x * a.z, x * a.y - y * a.x}; }
};
V read(const double *p, int j) { return {p[3 * j], p[3 * j + 1], p[3 * j + 2]}; }
void put(double *p, int j, V v) {
    p[3 * j] = v.x;
    p[3 * j + 1] = v.y;
    p[3 * j + 2] = v.z;
}
bool unit(V &v) {
    double l = v.norm();
    if (!(l > 1.e-9 && l < 1000))
        return false;
    v = v * (1. / l);
    return true;
}
struct R {
    V x, y, z; // columns
    V operator*(V v) const { return x * v.x + y * v.y + z * v.z; }
    R operator*(R b) const { return {(*this) * b.x, (*this) * b.y, (*this) * b.z}; }
    R transpose() const { return {{x.x, y.x, z.x}, {x.y, y.y, z.y}, {x.z, y.z, z.z}}; }
};
V swing(V x, V w, double c) { return x + w.cross(x) + w.cross(w.cross(x)) * c; }
bool turn(V a, V b, R &q) {
    if (!unit(a) || !unit(b) || a.dot(b) < -1. + 1.e-8)
        return false;
    const V w = a.cross(b);
    const double c = 1. / (1. + a.dot(b));
    q = {swing({1, 0, 0}, w, c), swing({0, 1, 0}, w, c), swing({0, 0, 1}, w, c)};
    return true;
}
V twist(V p, V axis, double angle) {
    double c = rf_cos(angle);
    return p * c + axis.cross(p) * rf_sin(angle) + axis * ((1. - c) * p.dot(axis));
}

struct Beam {
    int a, b, c;
    double stretch, grip;
    V p[Points], target[N], offset[N], rhs[N], d[N], u[N];
    double len[N], h[N], fraction[N], K[N][N];
    // Boundary conditions are Dirichlet on a,b,c. Unknown displacements are
    // a+1..b-1. Leave the boundary columns intact during Cholesky factorization.
    bool prepare(const double *shape, const double *metric, const double *reference, int n) {
        double sum = 0, total = 0;
        for (int j = 0; j < n; j++) {
            p[j] = read(shape, j);
            if (!(p[j].sq() < 1e5))
                return false;
        }
        for (int i = a; i <= c; i++) {
            V dest = read(reference, i);
            if (!(dest.sq() < 1e5))
                return false;
            target[i] = dest - p[i];
            offset[i] = {0, 0, 0};
            fraction[i] = total;
            if (i < c) {
                d[i] = p[i + 1] - p[i];
                len[i] = metric[i];
                if (!(len[i] >= .001 && len[i] <= 3 && d[i].norm() >= .001))
                    return false;
                sum += len[i];
                total += d[i].norm();
            }
            for (int j = a; j <= c; j++)
                K[i][j] = 0;
        }
        for (int i = a; i < c; i++) {
            h[i] = len[i] * (c - a) / sum;
            const double k = stretch / h[i] + (i == a ? grip / (h[i] * h[i]) : 0.);
            K[i][i] += k;
            K[i + 1][i + 1] += k;
            K[i][i + 1] -= k;
            K[i + 1][i] -= k;
        }
        for (int i = a + 1; i < b; i++) {
            double s = fraction[i] / fraction[b];
            fraction[i] = s * s * (3. - 2. * s);
        }
        for (int i = a; i < b; i++) {
            double r[3] = {1. / h[i], -1. / h[i] - 1. / h[i + 1], 1. / h[i + 1]};
            double k = 2. / (h[i] + h[i + 1]);
            for (int j = 0; j < 3; j++)
                for (int t = 0; t < 3; t++) {
                    double w = k * r[j] * r[t];
                    K[i + j][i + t] += w;
                    offset[i + j] = offset[i + j] + target[i + t] * w;
                }
        }
        for (int i = a + 1; i < b; i++)
            for (int j = a + 1; j <= i; j++) {
                double val = K[i][j];
                for (int t = a + 1; t < j; t++)
                    val -= K[i][t] * K[j][t];
                if (i == j) {
                    if (!(val > 1.e-14))
                        return false;
                    K[i][i] = __builtin_sqrt(val);
                } else
                    K[i][j] = val / K[j][j];
            }
        return true;
    }
    double energy() const {
        double value = (u[a + 1] - u[a]).sq() * grip / (h[a] * h[a]);
        for (int i = a; i < c; i++) {
            double e = (d[i] + (u[i + 1] - u[i])).norm() - len[i];
            value += stretch * e * e / h[i];
            if (i < b) {
                V m = (u[i + 1] - target[i + 1]);
                V r = (m - (u[i] - target[i])) * (1. / h[i]);
                V s = ((u[i + 2] - target[i + 2]) - m) * (1. / h[i + 1]);
                value += 2. * (s - r).sq() / (h[i] + h[i + 1]);
            }
        }
        return .5 * value;
    }
    double step() {
        for (int i = a + 1; i < b; i++) {
            rhs[i] = offset[i] - u[a] * K[i][a] - u[b] * K[i][b] - u[c] * K[i][c];
        }
        for (int i = a; i < c; i++) {
            V v = d[i] + (u[i + 1] - u[i]);
            if (!unit(v)) {
                v = d[i];
                if (!unit(v))
                    return -1;
            }
            V z = (v * len[i] - d[i]) * (stretch / h[i]);
            if (i > a && i < b)
                rhs[i] = rhs[i] - z;
            if (i + 1 < b)
                rhs[i + 1] = rhs[i + 1] + z;
        }
        for (int i = a + 1; i < b; i++) {
            for (int j = a + 1; j < i; j++)
                rhs[i] = rhs[i] - rhs[j] * K[i][j];
            rhs[i] = rhs[i] * (1. / K[i][i]);
        }
        double maxMotion = 0;
        for (int i = b - 1; i > a; i--) {
            for (int j = i + 1; j < b; j++)
                rhs[i] = rhs[i] - u[j] * K[j][i];
            V next = rhs[i] * (1. / K[i][i]);
            double diff = (next - u[i]).norm();
            if (diff > maxMotion)
                maxMotion = diff;
            u[i] = next;
        }
        return maxMotion;
    }

    // Transport the reference configuration and the displaced configuration
    // separately. Their composition maps each original junction tangent to
    // its predicted tangent. The twist at the right grip fixes the free roll.
    bool branches(V *x, int n, const double *roots, int mode, double left, double right,
                  double &angle) {
        angle = 0.;
        if (n == c + 1)
            return true;
        if (mode == 0) {
            for (int i = c + 1; i < n; i++) {
                int r = int(roots[i]);
                x[i] = x[r] + (p[i] - p[r]);
            }
            return true;
        }
        R center[N], frame;
        V tang[N];
        V old = d[a], now = x[a + 1] - x[a];
        if (!turn(old, now, frame))
            return false;
        for (int j = a + 1; j <= b; j++) {
            V oldMid = p[j + 1] - p[j - 1], mid = x[j + 1] - x[j - 1];
            V next = x[j + 1] - x[j];
            tang[j] = mid;
            if (!unit(tang[j]))
                return false;
            R l, r;
            if (mode == 1) {
                if (!turn(oldMid, mid, center[j]))
                    return false;
            } else {
                if (!turn(now, mid, l) || !turn(oldMid, old, r))
                    return false;
                center[j] = l * frame * r;
            }
            if (!turn(now, next, l) || !turn(d[j], old, r))
                return false;
            frame = l * frame * r;
            old = d[j];
            now = next;
        }
        R end;
        if (!turn(old, now, end) || !unit(now))
            return false;
        R err = end * frame.transpose();
        V skew = {err.y.z - err.z.y, err.z.x - err.x.z, err.x.y - err.y.x};
        angle = rf_atan(skew.dot(now), err.x.x + err.y.y + err.z.z - 1.);
        for (int i = c + 1; i < n; i++) {
            int r = int(roots[i]);
            double portion = double(r - a) / (b - a);
            double omega = mode == 1 || mode == 2 ? 0. : mode == 4 ? angle : portion * angle;
            omega += left * (1. - portion) + right * portion;
            x[i] = x[r] + twist(center[r] * (p[i] - p[r]), tang[r], omega);
        }
        return true;
    }
};
} // namespace
// mode: translate, local swing, parallel from left, both ends, right.
// Trace columns: initial and final objective, last update, largest stretch,
// principal twist closure, worst rise in objective over an iteration.
// init and template are separate. All arrays are dense xyz, frame-major.
extern "C" int rf_beam(int frames, int n, int trunk, int a, int iterations, int mode,
                       const double *settings, const double *init, const double *drive,
                       const double *roots, const double *metric, const double *reference,
                       double *positions, double *trace) {
    if (frames < 3 || frames > 20000 || trunk > N || n > Points || trunk > n || trunk < 5 ||
        a < 0 || a > trunk - 4 || iterations < 0 || iterations > 120 || mode < 0 || mode > 4 ||
        !settings || !init || !drive || !roots || !metric || !reference || !positions || !trace)
        return -1;
    int b = trunk - 2, c = trunk - 1;
    for (int i = trunk; i < n; i++)
        if (!(roots[i] > a && roots[i] < b && roots[i] == int(roots[i])))
            return -2;
    if (!(settings[0] >= 0 && settings[0] <= 1e5 && settings[1] >= 0 && settings[1] <= 1e5 &&
          settings[2] >= -3.142 && settings[2] <= 3.142 && settings[3] >= -3.142 &&
          settings[3] <= 3.142))
        return -3;
    Beam q;
    q.a = a;
    q.b = b;
    q.c = c;
    q.stretch = settings[0];
    q.grip = settings[1];
    if (!q.prepare(init + 3 * n, metric, reference, n))
        return -4;
    for (int f = 0; f < frames; f++) {
        V x[Points];
        int grip[3] = {a, b, c};
        for (int i = 0; i < 6; i++)
            trace[6 * f + i] = 0.;
        for (int j = 0; j < 3; j++) {
            V z = read(drive, 3 * f + j);
            if (!(z.sq() < 1.e5))
                return -5;
            int g = grip[j];
            if (f < 2 && (z - read(init, n * f + g)).norm() > 1e-8)
                return -6;
            q.u[g] = z - q.p[g];
            x[g] = z;
        }
        if (f < 2) {
            for (int i = 0; i < n; i++)
                x[i] = read(init, n * f + i);
        } else {
            for (int i = 0; i < a; i++)
                x[i] = q.p[i] + q.u[a];
            for (int i = a + 1; i < b; i++)
                q.u[i] = q.u[a] + (q.u[b] - q.u[a]) * q.fraction[i];
            double loss = q.energy(), rise = 0, last = 0;
            trace[6 * f] = loss;
            for (int k = 0; k < iterations; k++) {
                last = q.step();
                if (last < 0)
                    return -7;
                double next = q.energy();
                if (next - loss > rise)
                    rise = next - loss;
                loss = next;
            }
            trace[6 * f + 1] = loss;
            trace[6 * f + 2] = last;
            trace[6 * f + 5] = rise;
            for (int i = a + 1; i < b; i++)
                x[i] = q.p[i] + q.u[i];
            double strain = 0;
            for (int i = a; i < c; i++) {
                double value = __builtin_fabs((x[i + 1] - x[i]).norm() / q.len[i] - 1.);
                if (value > strain)
                    strain = value;
            }
            trace[6 * f + 3] = strain;
            if (!q.branches(x, n, roots, mode, settings[2], settings[3], trace[6 * f + 4]))
                return -8;
        }
        for (int i = 0; i < n; i++) {
            if (!(x[i].sq() < 1e5))
                return -9;
            put(positions, n * f + i, x[i]);
        }
    }
    return 0;
}
