// One threshold, one reset. Minimize worst expected regret over a finite
// collection of priors and a shared, unknown zero offset of the instrument.
// No runtime imports. Row-major doubles. All costs use the same units.
namespace {
constexpr int N = 128, G = 12, A = 12, K = 2 * N;
double high(double x, double y) {
    return x > y ? x : y;
}
double low(double x, double y) {
    return x < y ? x : y;
}

struct Sorted {
    double point[2 * K];
    int count;
    void add(double x) {
        int j = count;
        while (j && point[j - 1] > x)
            --j;
        if (j && point[j - 1] == x)
            return;
        for (int h = count; h > j; --h)
            point[h] = point[h - 1];
        point[j] = x;
        ++count;
    }
};

struct Choice {
    int site, no, yes;
    double cut, value;
    void offer(double v, double t, int k, int a, int b) {
        if (v < value - 1.e-9) {
            value = v;
            cut = t;
            site = k;
            no = a;
            yes = b;
        }
    }
};

struct Segment {
    int start;
    double fraction;
    double eval(const double *row) const {
        return row[start] + fraction * (row[start + 1] - row[start]);
    }
};

Segment at(const Sorted &knots, double x) {
    int l = 0, r = knots.count - 1;
    while (r > l + 1) {
        int m = (r + l) / 2;
        if (knots.point[m] <= x)
            l = m;
        else
            r = m;
    }
    double f = (x - knots.point[l]) / (knots.point[l + 1] - knots.point[l]);
    return {l, high(0, low(1, f))};
}

struct Lines {
    double left[2 * G], right[2 * G], floor;
    int count;

    double value(double t) const {
        double v = floor;
        for (int i = 0; i < count; ++i)
            v = high(v, left[i] + t * (right[i] - left[i]));
        return v;
    }
    void minimize(Choice &best, double x, double y, int site, int no, int yes) const {
        double bound = floor;
        for (int i = 0; i < count; ++i)
            bound = high(bound, low(left[i], right[i]));
        if (bound >= best.value - 1.e-9)
            return;
        // The maximum of affine functions is convex. A flat floor can
        // change the value but never excludes a minimizer of the other lines.
        best.offer(value(0), x, site, no, yes);
        best.offer(value(1), y, site, no, yes);
        for (int i = 0; i < count; ++i) {
            if (left[i] <= right[i])
                continue;
            for (int j = 0; j < count; ++j) {
                if (left[j] >= right[j])
                    continue;
                double l = left[i] - left[j], r = right[i] - right[j];
                if (l <= 0 || r >= 0)
                    continue;
                double f = l / (l - r);
                best.offer(value(f), x + f * (y - x), site, no, yes);
            }
        }
    }
};

// Noise can act as a coin even when no reading reveals anything. Find
// the best sensor-free lottery over all moves. For M = 1 + risk/scale,
// maximize sum(x) subject to Mx <= 1, x >= 0. The normalized primal and
// dual independently bound the no-sensor value in the original units.
bool mixture(int g, int a, const double risk[G][A], double *out) {
    double t[G + 1][A + G + 1], scale = 1.;
    const int rhs = a + g;
    int basic[G];
    for (int i = 0; i < g; ++i)
        for (int j = 0; j < a; ++j)
            scale = high(scale, risk[i][j]);
    for (int i = 0; i <= g; ++i) {
        for (int j = 0; j < a; ++j)
            t[i][j] = i < g ? 1. + risk[i][j] / scale : -1.;
        for (int j = 0; j < g; ++j)
            t[i][a + j] = i == j ? 1. : 0.;
        t[i][rhs] = i < g ? 1. : 0.;
        if (i < g)
            basic[i] = a + i;
    }
    for (int step = 0; step < 2048; ++step) {
        int enter = 0;
        while (enter < rhs && t[g][enter] >= -1.e-13)
            ++enter;
        if (enter == rhs)
            break;
        int leave = -1;
        double ratio = 0.;
        for (int i = 0; i < g; ++i) {
            double v = t[i][enter];
            if (v <= 1.e-13)
                continue;
            double r = t[i][rhs] / v;
            if (leave < 0 || r < ratio || (r == ratio && basic[i] < basic[leave])) {
                leave = i;
                ratio = r;
            }
        }
        if (leave < 0)
            return false;
        double pivot = t[leave][enter];
        for (int j = 0; j <= rhs; ++j)
            t[leave][j] /= pivot;
        for (int i = 0; i <= g; ++i)
            if (i != leave) {
                double factor = t[i][enter];
                for (int j = 0; j <= rhs; ++j)
                    t[i][j] -= factor * t[leave][j];
                t[i][enter] = 0.;
            }
        basic[leave] = enter;
    }
    double *move = out + 9, *group = out + 9 + A;
    for (int j = 0; j < A + G; ++j)
        move[j] = 0.;
    double sx = 0., sy = 0.;
    for (int i = 0; i < g; ++i) {
        if (basic[i] < a) {
            move[basic[i]] = high(0., t[i][rhs]);
            sx += move[basic[i]];
        }
        group[i] = high(0., t[g][a + i]);
        sy += group[i];
    }
    if (!(sx > 0 && sy > 0))
        return false;
    for (int i = 0; i < g; ++i)
        group[i] /= sy;
    for (int j = 0; j < a; ++j)
        move[j] /= sx;
    if (!(__builtin_fabs(sx - sy) < 1e-7))
        return false;
    double upper = 0., lower = 1.e9;
    for (int i = 0; i < g; ++i) {
        double s = 0.;
        for (int j = 0; j < a; ++j)
            s += risk[i][j] * move[j];
        upper = high(upper, s);
    }
    for (int j = 0; j < a; ++j) {
        double s = 0.;
        for (int i = 0; i < g; ++i)
            s += risk[i][j] * group[i];
        lower = low(lower, s);
    }
    out[7] = lower;
    out[8] = upper;
    return upper - lower <= 1.e-6 && lower - upper <= 1.e-6;
}
} // namespace

// weight[group,world], loss[action,world], reading[site,world].
// out[33] = fixed action and risk, optimal risk, site, cut, no action, yes action,
// no-sensor lower and upper bounds, 12 move weights, 12 group weights.
// A site of -1 means no improvement before paying for a measurement.
extern "C" int rf_banks(int n, int groups, int actions, int sites, double width, double bias,
                        const double *weight, const double *loss, const double *reading,
                        double *out) {
    if (n < 1 || n > N || groups < 1 || groups > G || actions < 1 || actions > A || sites < 1 ||
        sites > 256 || !weight || !loss || !reading || !out ||
        !(width >= 0.001 && width <= 10000 && bias >= 0 && bias <= 10000))
        return 1;
    double w[G][N], diff[A][N], risk[G][A];
    for (int g = 0; g < groups; ++g) {
        double mass = 0;
        for (int i = 0; i < n; ++i) {
            double v = weight[g * n + i];
            if (!(v >= 0 && v <= 1.e6))
                return 2;
            mass += v;
        }
        if (mass <= 1.e-12)
            return 2;
        for (int i = 0; i < n; ++i)
            w[g][i] = weight[g * n + i] / mass;
    }
    for (int i = 0; i < n; ++i) {
        double ideal = 1.e9;
        for (int a = 0; a < actions; ++a) {
            double v = loss[a * n + i];
            if (!(v >= 0 && v <= 1.e6))
                return 3;
            ideal = low(ideal, v);
        }
        for (int a = 0; a < actions; ++a)
            diff[a][i] = loss[a * n + i] - ideal;
    }

    Choice best{-1, 0, 0, 0., 1.e9};
    for (int a = 0; a < actions; ++a) {
        double worst = 0;
        for (int g = 0; g < groups; ++g) {
            double s = 0;
            for (int i = 0; i < n; ++i)
                s += w[g][i] * diff[a][i];
            risk[g][a] = s;
            worst = high(worst, s);
        }
        best.offer(worst, 0, -1, a, a);
    }
    if (!mixture(groups, actions, risk, out))
        return 5;
    int fixed = best.no;
    double base = best.value;
    for (int k = 0; k < sites; ++k) {
        Sorted knots, changes;
        knots.count = changes.count = 0;
        const double *z = reading + k * n;
        for (int i = 0; i < n; ++i) {
            if (!(z[i] >= -1.e6 && z[i] <= 1.e6))
                return 4;
            knots.add(z[i] - width);
            knots.add(z[i] + width);
        }
        if (best.value <= 1.e-9 || actions < 2)
            continue;
        double yes[G][A][K];
        for (int h = 0; h < knots.count; ++h) {
            double t = knots.point[h], p[N];
            changes.add(t - bias);
            changes.add(t + bias);
            for (int i = 0; i < n; ++i)
                p[i] = high(0, low(1, .5 + (z[i] - t) / (2 * width)));
            for (int g = 0; g < groups; ++g) {
                double wp[N];
                for (int i = 0; i < n; ++i)
                    wp[i] = w[g][i] * p[i];
                for (int a = 0; a < actions; ++a) {
                    double s = 0;
                    for (int i = 0; i < n; ++i)
                        s += wp[i] * diff[a][i];
                    yes[g][a][h] = s;
                }
            }
        }
        for (int a = 0; a < actions; ++a)
            for (int b = 0; b < actions; ++b) {
                if (a == b)
                    continue;
                double curve[G][K], peak[K];
                for (int h = 0; h < knots.count; ++h) {
                    peak[h] = 0;
                    for (int g = 0; g < groups; ++g) {
                        curve[g][h] = risk[g][a] + (yes[g][b][h] - yes[g][a][h]);
                        peak[h] = high(peak[h], curve[g][h]);
                    }
                }
                // A common zero error shifts the threshold through [t-bias,t+bias].
                // Each family's worst value is at a window end or an enclosed
                // knot. Between successive changes the enclosed knots are fixed.
                int lo = 0, hi = 0;
                for (int h = 1; h < changes.count; ++h) {
                    double x = changes.point[h - 1], y = changes.point[h];
                    while (lo < knots.count && knots.point[lo] + bias < y)
                        ++lo;
                    while (hi < knots.count && knots.point[hi] - bias <= x)
                        ++hi;
                    Lines lines;
                    lines.floor = 0;
                    for (int m = lo; m < hi; ++m)
                        lines.floor = high(lines.floor, peak[m]);
                    if (lines.floor >= best.value - 1.e-9)
                        continue;
                    lines.count = 0;
                    for (int side = -1; side <= (bias == 0. ? -1 : 1); side += 2) {
                        Segment l = at(knots, x + side * bias);
                        Segment r = at(knots, y + side * bias);
                        for (int g = 0; g < groups; ++g) {
                            lines.left[lines.count] = l.eval(curve[g]);
                            lines.right[lines.count] = r.eval(curve[g]);
                            ++lines.count;
                        }
                    }
                    lines.minimize(best, x, y, k, a, b);
                }
            }
    }
    out[0] = fixed;
    out[1] = base;
    out[2] = best.value;
    out[3] = best.site;
    out[4] = best.cut;
    out[5] = best.no;
    out[6] = best.yes;
    return 0;
}
