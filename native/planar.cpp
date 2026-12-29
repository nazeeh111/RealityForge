// Planar quasi-static rod with prescribed endpoints and optional socket turns.
// SI inputs are scaled by the mean initial span. One causal load increment
// per recorded tick. See docs/board.md for loss, assumptions and controls.
#if defined(__wasm__)
extern "C" {
__attribute__((import_module("math"), import_name("atan2"))) double rf_atan(double, double);
__attribute__((import_module("math"), import_name("sin"))) double rf_sin(double);
__attribute__((import_module("math"), import_name("cos"))) double rf_cos(double);
__attribute__((import_module("math"), import_name("remainder"))) double rf_mod(double, double);
__attribute__((import_module("mem"), import_name("memset"))) void *memset(void *, int, unsigned);
__attribute__((import_module("mem"), import_name("memcpy"))) void *memcpy(void *, const void *,
                                                                          unsigned);
}
#else
#include <cmath>
namespace {
double rf_atan(double y, double x) {
    return std::atan2(y, x);
}
double rf_cos(double x) {
    return std::cos(x);
}
double rf_sin(double x) {
    return std::sin(x);
}
double rf_mod(double x, double y) {
    return std::remainder(x, y);
}
} // namespace
#endif

namespace {
double bigger(double x, double y) {
    return x > y ? x : y;
}
double smaller(double x, double y) {
    return x < y ? x : y;
}
constexpr int Max = 40;
struct V {
    double x, y;
    V operator+(V p) const { return {x + p.x, y + p.y}; }
    V operator-(V p) const { return {x - p.x, y - p.y}; }
    V operator*(double a) const { return {x * a, y * a}; }
    double dot(V p) const { return x * p.x + y * p.y; }
    double sq() const { return dot(*this); }
    double length() const { return __builtin_sqrt(sq()); }
};
double wrap(double a) {
    return rf_mod(a, 6.28318530717958647693);
}
V read(const double *x, int j) {
    return {x[j * 2], x[j * 2 + 1]};
}
void write(double *x, int j, V p) {
    x[2 * j] = p.x;
    x[2 * j + 1] = p.y;
}
struct Angles {
    double v[Max];
    double &operator[](int j) { return v[j]; }
    double operator[](int j) const { return v[j]; }
};

struct Rod {
    int n;
    double stiffness, left, right, drag, smooth, hold, stepCap, metric;
    V start, finish, previous[Max + 1], position[Max + 1], anchor[Max + 1], normal[Max];
    double length[Max], init[Max], slope[Max], reference[Max], targetA, targetB;
    double mat[Max][Max], grad[Max], delta[Max];
    Angles q{};
    int law;
    bool prepare(const double *input, const double *config) {
        stiffness = config[0] / n;
        left = config[1];
        right = config[2];
        drag = config[3];
        smooth = config[4];
        const double rest = config[5];
        hold = config[6];
        stepCap = config[7];
        if (!(stiffness > 0. && left >= 0. && right >= 0. && drag >= 0. && smooth > 0 &&
              stepCap > 0. && stepCap <= 1.5 && rest >= 0 && rest <= 1.5 && hold >= 0 &&
              hold <= 1))
            return false;
        metric = 0.;
        for (int j = 0; j < n; j++) {
            V e = read(input, j + 1) - read(input, j);
            length[j] = e.length();
            if (!(length[j] >= .001 && length[j] <= 3))
                return false;
            metric += length[j];
            q[j] = init[j] = rf_atan(e.y, e.x);
            if (j > 0)
                reference[j] = rest * wrap(init[j] - init[j - 1]);
        }
        metric /= n;
        for (int j = 0; j <= n; j++) {
            anchor[j] = previous[j] = read(input, j) * (1. / metric);
            if (j < n)
                length[j] /= metric;
        }
        return true;
    }

    double value(const Angles &angle, bool linearize) {
        V cum{0., 0.};
        double sum = 0.;
        if (linearize)
            for (int i = 0; i < n; i++) {
                grad[i] = 0.;
                for (int j = 0; j <= i; j++)
                    mat[i][j] = 0.;
            }
        for (int i = 0; i < n; i++) {
            V span = V{rf_cos(angle[i]), rf_sin(angle[i])} * length[i];
            cum = cum + span;
            position[i + 1] = start + cum;
            normal[i] = {-span.y, span.x};
            if (i) {
                double residual = wrap(angle[i] - angle[i - 1] - reference[i]);
                sum += .5 * residual * residual;
                if (linearize) {
                    grad[i] += residual;
                    grad[i - 1] -= residual;
                    mat[i][i] += 1.;
                    mat[i - 1][i - 1] += 1.;
                    mat[i][i - 1] -= 1.;
                }
            }
        }
        V gap = position[n] - finish;
        double a = wrap(angle[0] - targetA), b = wrap(angle[n - 1] - targetB);
        sum += .5 * (left * a * a + right * b * b + stiffness * gap.sq());
        if (linearize) {
            grad[0] += left * a;
            grad[n - 1] += right * b;
            mat[0][0] += left;
            mat[n - 1][n - 1] += right;
        }
        // Correct the end residual by distributing it over the links. The
        // derivative at vertex j has scalar factor [i<j] - j/n for angle i.
        position[0] = start;
        position[n] = finish;
        V force[Max + 1], weighted{0., 0.};
        double w[Max + 1], second = 0.;
        for (int j = 1; j < n; j++) {
            double s = double(j) / n;
            position[j] = position[j] - gap * s;
            V diff = position[j] - (law == 2 ? anchor[j] : previous[j]);
            const double r2 = diff.sq();
            if (law == 0) {
                sum += .5 * drag * r2;
                w[j] = drag;
            } else if (law == 2) {
                // Exact minimization over a local planar slider with an
                // isotropic yield surface. See commit below for the update.
                const double r = __builtin_sqrt(r2);
                w[j] = drag / bigger(r, smooth);
                sum += drag * (r <= smooth ? .5 * r2 / smooth : r - .5 * smooth);
            } else {
                double len = __builtin_sqrt(r2 + smooth * smooth);
                sum += drag * (len - smooth);
                w[j] = drag / len;
            }
            if (linearize) {
                second += s * s * w[j];
                force[j] = diff * w[j];
                weighted = weighted + force[j] * s;
            }
        }
        if (linearize) {
            V total = gap * stiffness - weighted;
            double tail = 0., area = 0.;
            for (int i = n - 1; i >= 0; i--) {
                if (i < n - 1) {
                    tail += w[i + 1];
                    area += w[i + 1] * double(i + 1) / n;
                    total = total + force[i + 1];
                }
                suffix[i] = tail;
                slope[i] = area;
                grad[i] += normal[i].dot(total);
                for (int j = i; j < n; j++) {
                    // sum of weighted H_ki H_kj. When j >= i the first
                    // intersection is the tail strictly beyond j.
                    mat[j][i] += normal[i].dot(normal[j]) *
                                 (stiffness + suffix[j] - slope[i] - slope[j] + second);
                }
            }
        }
        return sum;
    }
    double suffix[Max];
    bool direction() {
        for (int j = 0; j < n; j++) {
            double rhs = -grad[j];
            for (int k = 0; k <= j; k++) {
                double x = mat[j][k];
                for (int l = 0; l < k; l++)
                    x -= mat[j][l] * mat[k][l];
                if (k == j) {
                    if (!(x + 1.e-5 > 0))
                        return false;
                    mat[j][j] = __builtin_sqrt(x + 1.e-5);
                } else {
                    mat[j][k] = x / mat[k][k];
                    rhs -= mat[j][k] * delta[k];
                }
            }
            delta[j] = rhs / mat[j][j];
        }
        for (int j = n - 1; j >= 0; j--) {
            double rhs = delta[j];
            for (int k = j + 1; k < n; k++)
                rhs -= mat[k][j] * delta[k];
            delta[j] = rhs / mat[j][j];
        }
        return true;
    }
    bool solve(const double *d, int iters, double *out, double *stats) {
        start = read(d, 0) * (1. / metric);
        finish = read(d, 1) * (1. / metric);
        targetA = init[0] + d[4];
        targetB = init[n - 1] + d[5];
        for (int i = 0; i < n; i++)
            q[i] = init[i] + hold * wrap(q[i] - init[i]);
        double first = value(q, false), last = first, step = 0.;
        int used = 0;
        for (int it = 0; it < iters; it++) {
            value(q, true);
            if (!direction())
                return false;
            double top = 0.;
            for (int j = 0; j < n; j++)
                top = bigger(top, __builtin_fabs(delta[j]));
            if (top < 1.e-8)
                break;
            double scale = smaller(1., stepCap / top);
            bool success = false;
            for (int k = 0; k < 10; k++) {
                Angles next = q;
                for (int j = 0; j < n; j++)
                    next[j] += scale * delta[j];
                double v = value(next, false);
                if (v < last) {
                    q = next;
                    last = v;
                    step = scale * top;
                    success = true;
                    used++;
                    break;
                }
                scale *= .5;
            }
            if (!success)
                break;
        }
        const double final = value(q, false);
        if (!(final <= first + 1e-12) || !__builtin_isfinite(final))
            return false;
        double maxStrain = 0., slip = 0.;
        for (int j = 0; j <= n; j++) {
            if (j > 0 && j < n) {
                if (law == 2) {
                    // Commit only once after the accepted iterations.
                    V shift = position[j] - anchor[j];
                    double r = shift.length();
                    if (r > smooth) {
                        anchor[j] = position[j] - shift * (smooth / r);
                        slip += r - smooth;
                    }
                } else {
                    slip += (position[j] - previous[j]).length();
                }
            }
            previous[j] = position[j];
            write(out, j, position[j] * metric);
            if (j > 0)
                maxStrain =
                    bigger(maxStrain,
                           __builtin_fabs(
                               (position[j] - position[j - 1]).length() / length[j - 1] - 1.));
        }
        write(out, 0, read(d, 0));
        write(out, n, read(d, 1));
        stats[0] = first;
        stats[1] = final;
        stats[2] = step;
        stats[3] = used;
        stats[4] = maxStrain;
        stats[5] = slip * metric / (n - 1);
        return true;
    }
};
} // namespace

extern "C" int rf_planar(int steps, int points, int curves, int iterations, int law,
                         const double *input, const double *command, const double *config,
                         double *output, double *trace) {
    if (steps < 3 || steps > 3000 || points < 4 || points > Max + 1 || curves < 1 ||
        curves > 32 || iterations < 0 || iterations > 60 || law < 0 || law > 2 || !input ||
        !command || !config || !output || !trace)
        return 1;
    for (int i = 0; i < 8 * curves; i++)
        if (!(__builtin_fabs(config[i]) < 1.e8))
            return 2;
    for (int i = 0; i < 6 * steps * curves; i++)
        if (!(__builtin_fabs(command[i]) < 100.))
            return 3;
    for (int i = 0; i < 4 * curves * points; i++) {
        if (!(__builtin_fabs(input[i]) < 100.))
            return 4;
        output[i] = input[i];
    }
    for (int i = 0; i < 12 * curves; i++)
        trace[i] = 0.;
    for (int c = 0; c < curves; c++) {
        Rod r{};
        r.n = points - 1;
        r.law = law;
        if (!r.prepare(input + 2 * (curves + c) * points, config + c * 8))
            return 5;
        for (int k = 0; k < steps; k++) {
            int row = k * curves + c;
            if (k < 2) {
                const double *p = input + 2 * row * points;
                if ((read(p, 0) - read(command + 6 * row, 0)).sq() > 1e-16 ||
                    (read(p, r.n) - read(command + 6 * row, 1)).sq() > 1e-16)
                    return 6;
            } else if (!r.solve(command + 6 * row, iterations, output + 2 * row * points,
                                trace + 6 * row))
                return 7;
        }
    }
    return 0;
}
