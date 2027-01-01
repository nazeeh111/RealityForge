// Best fixed convex combination up to a single registration translation.
// A small restricted game proposes solutions. Only integer witnesses and
// feasible weights leave this module. Consumers re-evaluate both bounds.
namespace {
constexpr int K = 13, C = 96, D = 1000000;
using Int = long long;
static_assert(sizeof(int) == 4 && sizeof(Int) == 8, "Require 32 and 64 bit integers");

struct Contrast {
    int high, low, axis;
    bool same(const Contrast &v) const { return high == v.high && low == v.low && axis == v.axis; }
};

struct Data {
    const int *rows;
    int n, k, skip;

    const int *sample(int i) const { return rows + i * (1 + 3 * k); }
    int gap(const Contrast &q, int j) const {
        int d = 1 + q.axis * k + j;
        return sample(q.high)[d] - sample(q.low)[d];
    }
    // Residual in micrometres times D, with no division by two.
    Int separate(const int *mix, Contrast &choice) const {
        Int lo[3], hi[3];
        int a[3], b[3];
        bool first = true;
        for (int i = 0; i < n; ++i) {
            const int *p = sample(i);
            if (*p++ == skip)
                continue;
            for (int d = 0; d < 3; ++d) {
                Int v = 0;
                for (int j = 0; j < k; ++j)
                    v += Int(*p++) * mix[j];
                if (first || v < lo[d]) {
                    lo[d] = v;
                    a[d] = i;
                }
                if (first || v > hi[d]) {
                    hi[d] = v;
                    b[d] = i;
                }
            }
            first = false;
        }
        if (first)
            return -1;
        int d = 0;
        for (int h = 1; h < 3; ++h)
            if (hi[h] - lo[h] > hi[d] - lo[d])
                d = h;
        choice = {b[d], a[d], d};
        return hi[d] - lo[d];
    }
};

// Round a simplex vector to a nonnegative, exactly normalized rational one.
// A missing or ill-conditioned restricted solution can leave a wider bracket.
bool portions(double *v, int count, int *out) {
    double total = 0;
    int most = 0;
    for (int j = 0; j < count; ++j) {
        if (!(v[j] >= -1.e-6 && v[j] < 1.e6))
            return false;
        if (v[j] < 0)
            v[j] = 0;
        total += v[j];
        if (v[j] > v[most])
            most = j;
    }
    if (!(total > 1.e-10))
        return false;
    int rest = D;
    for (int j = 0; j < count; ++j) {
        out[j] = int(D * v[j] / total + .5);
        rest -= out[j];
    }
    out[most] += rest;
    return out[most] >= 0;
}

// Model i pays A_ij for signed contrast j. The dual chooses a distribution
// over contrasts to maximize the smallest payment. For M = 2 - A/scale,
// maximize sum(x) with Mx <= 1, x >= 0. The normalized shadow prices give
// the model weights. Bland ordering makes degenerate pivots reproducible.
bool game(const Data &data, const Contrast *cuts, int n, int *mix, int *shares) {
    const int k = data.k, rhs = k + n;
    double tab[K + 1][K + C + 1], scale = 1;
    int basis[K];
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < n; ++j) {
            const int v = data.gap(cuts[j], i);
            if (__builtin_fabs(double(v)) > scale)
                scale = __builtin_fabs(double(v));
        }
    for (int i = 0; i <= k; ++i) {
        for (int j = 0; j < n; ++j)
            tab[i][j] = i < k ? 2. - data.gap(cuts[j], i) / scale : -1.;
        for (int j = 0; j < k; ++j)
            tab[i][n + j] = i == j ? 1. : 0.;
        tab[i][rhs] = i < k ? 1. : 0.;
        if (i < k)
            basis[i] = n + i;
    }
    for (int step = 0; step < 1024; ++step) {
        int column = 0;
        while (column < rhs && tab[k][column] >= -1.e-12)
            ++column;
        if (column == rhs)
            break;
        int row = -1;
        double ratio = 0;
        for (int i = 0; i < k; ++i) {
            if (tab[i][column] <= 1.e-12)
                continue;
            double r = tab[i][rhs] / tab[i][column];
            if (row < 0 || r < ratio || (r == ratio && basis[i] < basis[row])) {
                row = i;
                ratio = r;
            }
        }
        if (row < 0)
            return false;
        double pivot = tab[row][column];
        for (int j = 0; j <= rhs; ++j)
            tab[row][j] /= pivot;
        for (int i = 0; i <= k; ++i) {
            if (i == row)
                continue;
            const double a = tab[i][column];
            for (int j = 0; j <= rhs; ++j)
                tab[i][j] -= a * tab[row][j];
            tab[i][column] = 0;
        }
        basis[row] = column;
    }
    double u[C], w[K];
    for (int j = 0; j < n; ++j)
        u[j] = 0.;
    for (int i = 0; i < k; ++i) {
        if (basis[i] < n)
            u[basis[i]] = tab[i][rhs];
        w[i] = tab[k][n + i];
    }
    return portions(u, n, shares) && portions(w, k, mix);
}
} // namespace

// Each row holds marker ID then the residuals by axis, then model. Omit
// marker 'skip' (or -1 for none). The output needs 1+5*k signed integers.
// Return number of separating pairs or a negative input error.
extern "C" int rf_witness(int n, int k, int skip, const int *rows, int *out) {
    if (!rows || !out || n <= 0 || n > 150000 || k < 1 || k > K || skip < -1 || skip > 95)
        return -1;
    Data data{rows, n, k, skip};
    for (int i = 0; i < n; ++i) {
        auto p = data.sample(i);
        if (p[0] < 0 || p[0] > 95)
            return -2;
        for (int j = 1; j <= 3 * k; ++j)
            if (p[j] > 100000000 || p[j] < -100000000)
                return -2;
    }
    Contrast cuts[C];
    int mix[K], shares[C];
    for (int i = 0; i < k; ++i)
        mix[i] = D / k + (i < D % k ? 1 : 0);
    out[0] = 0;
    Int upper = 1LL << 60, lower = 0;
    for (int ncuts = 0;; ++ncuts) {
        Contrast q;
        const Int value = data.separate(mix, q);
        if (value < 0)
            return -3;
        if (value < upper) {
            upper = value;
            for (int i = 0; i < k; ++i)
                out[1 + i] = mix[i];
        }
        if (upper - lower <= D / 4 || ncuts == C)
            break;
        for (int j = 0; j < ncuts; ++j)
            if (cuts[j].same(q))
                return out[0];
        cuts[ncuts] = q;
        if (!game(data, cuts, ncuts + 1, mix, shares))
            break;
        Int bound = 1LL << 60;
        for (int i = 0; i < k; ++i) {
            Int v = 0;
            for (int j = 0; j <= ncuts; ++j)
                v += Int(shares[j]) * data.gap(cuts[j], i);
            if (v < bound)
                bound = v;
        }
        if (bound > lower) {
            lower = bound;
            int count = 0;
            for (int j = 0; j <= ncuts; ++j) {
                if (shares[j] <= 0)
                    continue;
                if (count == k)
                    return -4;
                int *p = out + 1 + k + 4 * count++;
                p[0] = cuts[j].high;
                p[1] = cuts[j].low;
                p[2] = cuts[j].axis;
                p[3] = shares[j];
            }
            out[0] = count;
        }
    }
    return out[0];
}
