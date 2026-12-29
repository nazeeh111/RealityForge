// Second variation and opposing descent checks for the planar rod.
// This separate entry point leaves the registered solver and its forecasts
// unchanged. It shares the original energy, geometry and slider update.
#include "planar.cpp"

namespace {
constexpr double eps = 1.e-8;
constexpr double pi = 3.14159265358979323846;
using Matrix = double[Max][Max];
double absd(double a) {
    return __builtin_fabs(a);
}

void boundary(Rod &r, const double *d) {
    r.start = read(d, 0) * (1. / r.metric);
    r.finish = read(d, 1) * (1. / r.metric);
    r.targetA = r.init[0] + d[4];
    r.targetB = r.init[r.n - 1] + d[5];
}

// Differentiate the actual energy a second time at q. Rod::mat contains
// the positive normal-equation term. It omits the geometric stiffness of
// the spans and the radial derivative of the friction weight. Use the
// PREVIOUS anchor and shape, before committing the new state.
bool curvature(Rod &r, Matrix &H, double &gradient) {
    const int n = r.n;
    r.value(r.q, true);
    V span[Max], gap = r.start - r.finish;
    gradient = 0.;
    bool smooth = true;
    for (int i = 0; i < n; i++) {
        if (i && absd(wrap(r.q[i] - r.q[i - 1] - r.reference[i])) > pi - eps)
            smooth = false;
        span[i] = {r.normal[i].y, -r.normal[i].x};
        gap = gap + span[i];
        gradient = bigger(gradient, absd(r.grad[i]));
        for (int k = 0; k <= i; k++)
            H[i][k] = r.mat[i][k];
    }
    if ((r.left > 0. && absd(wrap(r.q[0] - r.targetA)) > pi - eps) ||
        (r.right > 0. && absd(wrap(r.q[n - 1] - r.targetB)) > pi - eps))
        smooth = false;
    for (int i = 0; i < n; i++)
        H[i][i] -= r.stiffness * span[i].dot(gap);
    for (int j = 1; j < n; j++) {
        V shift = r.position[j] - (r.law == 2 ? r.anchor[j] : r.previous[j]);
        const double len = shift.length();
        double root = 1., radial = 0.;
        if (r.law == 1) {
            root = __builtin_sqrt(shift.sq() + r.smooth * r.smooth);
            radial = r.drag / (root * root * root);
        }
        if (r.law == 2) {
            root = bigger(len, r.smooth);
            if (len > r.smooth)
                radial = r.drag / (root * root * root);
            if (r.drag > 0. && absd(len - r.smooth) < eps)
                smooth = false;
        }
        const double s = double(j) / n;
        double z[Max];
        for (int i = 0; i < n; i++) {
            const double factor = (i < j ? 1. : 0.) - s;
            H[i][i] -= factor * r.drag / root * span[i].dot(shift);
            z[i] = factor * r.normal[i].dot(shift);
            if (radial > 0.)
                for (int k = 0; k <= i; k++)
                    H[i][k] -= radial * z[i] * z[k];
        }
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++)
            H[j][i] = H[i][j];
    return smooth;
}

// Screening only. When the shifted matrix factors, no direction can
// have curvature more negative than the tested tolerance in exact math.
bool factor(const Matrix &H, int n) {
    Matrix a;
    for (int i = 0; i < n; i++)
        for (int j = 0; j <= i; j++) {
            double v = H[i][j];
            for (int k = 0; k < j; k++)
                v -= a[i][k] * a[j][k];
            if (i == j) {
                if (!(v + eps > 0.))
                    return false;
                a[i][j] = __builtin_sqrt(v + eps);
            } else
                a[i][j] = v / a[j][j];
        }
    return true;
}

// Small dense symmetric Jacobi rotations. Always recompute the signed
// curvature of the returned direction against the original matrix.
double direction(const Matrix &H, int n, Angles &v) {
    Matrix A, Q;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            A[i][j] = H[i][j];
            Q[i][j] = i == j ? 1. : 0.;
        }
    for (int sweep = 0; sweep < 18; sweep++) {
        double peak = 0.;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) {
                const double y = A[i][j];
                peak = bigger(peak, absd(y));
                if (absd(y) <= 1.e-12)
                    continue;
                const double tau = (A[j][j] - A[i][i]) / (2. * y);
                const double t =
                    (tau < 0. ? -1. : 1.) / (absd(tau) + __builtin_sqrt(1. + tau * tau));
                const double c = 1. / __builtin_sqrt(1. + t * t), s = c * t;
                A[i][i] -= t * y;
                A[j][j] += t * y;
                A[i][j] = A[j][i] = 0.;
                for (int k = 0; k < n; k++) {
                    if (k != i && k != j) {
                        const double a = A[k][i], b = A[k][j];
                        A[k][i] = A[i][k] = c * a - s * b;
                        A[k][j] = A[j][k] = s * a + c * b;
                    }
                    const double a = Q[k][i], b = Q[k][j];
                    Q[k][i] = c * a - s * b;
                    Q[k][j] = s * a + c * b;
                }
            }
        if (peak <= 1.e-11)
            break;
    }
    int k = 0;
    for (int i = 1; i < n; i++)
        if (A[i][i] < A[k][k])
            k = i;
    double norm = 0., d = 0., peak = 0.;
    for (int i = 0; i < n; i++) {
        v[i] = Q[i][k];
        norm += v[i] * v[i];
        peak = bigger(peak, absd(v[i]));
        for (int j = 0; j < n; j++)
            d += v[i] * H[i][j] * Q[j][k];
    }
    for (int i = 0; i < n; i++)
        v[i] /= peak;
    return d / norm;
}

struct Step {
    Rod state;
    double point[2 * (Max + 1)], stats[6];
    bool run(const Rod &prev, const double *d, int count) {
        state = prev;
        return state.solve(d, count, point, stats);
    }
};

// A trial seed changes only the optimization angles. The prior endpoints,
// rest shape, imposed motion and dissipation history remain identical.
bool candidate(const Rod &prev, const double *drive, int iters, Rod &test, const Angles &v,
               double sign, double ref, Step &s) {
    double best = ref;
    Angles seed = test.q;
    for (double a = .001; a <= 1.55; a *= 1.75) {
        Angles next = test.q;
        for (int i = 0; i < test.n; i++)
            next[i] += sign * a * v[i];
        const double val = test.value(next, false);
        if (val < best) {
            best = val;
            seed = next;
        }
    }
    if (!(best < ref - 1.e-10))
        return false;
    s.state = prev;
    s.state.q = seed;
    s.state.hold = 1.;
    bool ok = s.state.solve(drive, iters, s.point, s.stats);
    s.state.hold = prev.hold;
    if (!ok || !(s.stats[1] < ref - 1.e-10))
        return false;
    return true;
}

// Positive means a leftward bow when facing the final grip, using the
// interior vertex at which two proposed shapes are most separated.
double compare(const Step &a, const Step &b, int n, int &node) {
    double d = 0.;
    node = 1;
    for (int i = 1; i < n; i++) {
        const double gap = (read(a.point, i) - read(b.point, i)).sq();
        if (gap > d) {
            d = gap;
            node = i;
        }
    }
    return 1000. * __builtin_sqrt(d);
}
double side(const Step &a, const Step &b, int n, int node) {
    V baseline = read(a.point, n) - read(a.point, 0);
    V delta = read(a.point, node) - read(b.point, node);
    return baseline.x * delta.y - baseline.y * delta.x;
}

int tick(Rod &prev, const double *d, int iters, int choice, double *out, double *stats,
         double *note) {
    Step base, pos, neg;
    if (!base.run(prev, d, iters))
        return 7;
    const double ref = base.stats[1];
    const Step *selected = &base;
    note[0] = note[1] = note[2] = ref;
    Rod test = prev;
    boundary(test, d);
    test.q = base.state.q;
    Matrix H;
    double g;
    const bool smooth = curvature(test, H, g);
    note[4] = g;
    if (!smooth)
        note[6] = -1.;
    else if (!factor(H, prev.n)) {
        Angles v;
        const double bend = direction(H, prev.n, v);
        note[3] = bend;
        if (bend < -eps) {
            note[6] = 1.;
            const bool plus = candidate(prev, d, iters, test, v, 1., ref, pos);
            const bool minus = candidate(prev, d, iters, test, v, -1., ref, neg);
            const Step *a = plus ? &pos : &base, *b = minus ? &neg : &base;
            int node = 0;
            note[5] = compare(*a, *b, prev.n, node);
            note[8] = node;
            if (side(*a, *b, prev.n, node) < 0.) {
                const Step *swap = a;
                a = b;
                b = swap;
            }
            note[1] = a->stats[1];
            note[2] = b->stats[1];
            if (plus || minus)
                note[6] = 2.;
            if (plus && minus && note[5] >= 1.)
                note[6] = 3.;
            if (choice && (plus || minus)) {
                if (note[6] == 3.)
                    selected = choice > 0 ? a : b;
                else
                    selected = note[1] < note[2] ? a : b;
                note[7] = selected == a ? 1. : -1.;
            }
        }
    }
    for (int j = 0; j < 2 * (prev.n + 1); j++)
        out[j] = selected->point[j];
    for (int k = 0; k < 6; k++)
        stats[k] = selected->stats[k];
    stats[0] = base.stats[0];
    prev = selected->state;
    return 0;
}
} // namespace

// No mode alters the two starts. 0 audits the original solve in place.
// +1 and -1 choose the left or right solution on a two-way descent.
// Per step: unmodified cost, left cost, right cost, signed curvature,
// gradient infinity norm, separation in mm, status, chosen side, node.
extern "C" int rf_buckle(int steps, int points, int cables, int iters, int law,
                         const double *initial, const double *command, const double *config,
                         double *out, double *trace, const int *mode, double *report) {
    if (!mode || !report)
        return 1;
    if (steps < 3 || steps > 3000 || points < 4 || points > Max + 1 || cables < 1 ||
        cables > 32 || iters < 1 || iters > 60 || law < 0 || law > 2 || !initial || !command ||
        !config || !out || !trace)
        return 1;
    for (int i = 0; i < 4 * cables * points; i++) {
        if (!(absd(initial[i]) < 100.))
            return 4;
        out[i] = initial[i];
    }
    for (int i = 0; i < 6 * steps * cables; i++)
        if (!(absd(command[i]) < 100.))
            return 3;
    for (int i = 0; i < 8 * cables; i++)
        if (!(absd(config[i]) < 1.e8))
            return 2;
    for (int i = 0; i < 12 * cables; i++)
        trace[i] = 0.;
    for (int i = 0; i < 9 * steps * cables; i++)
        report[i] = 0.;
    for (int c = 0; c < cables; c++) {
        if (mode[c] < -1 || mode[c] > 1)
            return 8;
        Rod r{};
        r.n = points - 1;
        r.law = law;
        if (!r.prepare(initial + 2 * (cables + c) * points, config + 8 * c))
            return 5;
        for (int i = 0; i < steps; i++) {
            int idx = i * cables + c;
            const double *d = command + 6 * idx;
            if (i < 2) {
                const double *a = initial + 2 * idx * points;
                if ((read(a, 0) - read(d, 0)).sq() > 1.e-16 ||
                    (read(a, r.n) - read(d, 1)).sq() > 1.e-16)
                    return 6;
            } else {
                int code = tick(r, d, iters, mode[c], out + idx * 2 * points, trace + idx * 6,
                                report + idx * 9);
                if (code)
                    return code;
            }
        }
    }
    return 0;
}

#if !defined(__wasm__)
// Independent validation interface. Positions in metres, angles in radians.
extern "C" int rf_variation(int points, int law, const double *start, const double *previous,
                            const double *anchor, const double *d, const double *config,
                            const double *angles, double *result) {
    if (points < 4 || points > Max + 1 || law < 0 || law > 2 || !start || !previous || !anchor ||
        !d || !config || !angles || !result)
        return 1;
    Rod r{};
    r.n = points - 1;
    r.law = law;
    if (!r.prepare(start, config))
        return 5;
    boundary(r, d);
    for (int j = 0; j < points; j++) {
        r.previous[j] = read(previous, j) * (1. / r.metric);
        r.anchor[j] = read(anchor, j) * (1. / r.metric);
        if (j < r.n)
            r.q[j] = angles[j];
    }
    Matrix H;
    double g;
    if (!curvature(r, H, g))
        return 9;
    result[0] = r.value(r.q, false);
    for (int i = 0; i < r.n; i++) {
        result[1 + i] = r.grad[i];
        for (int j = 0; j < r.n; j++)
            result[1 + r.n + i * r.n + j] = H[i][j];
    }
    Angles v;
    result[1 + r.n + r.n * r.n] = direction(H, r.n, v);
    return 0;
}
#endif
