// Distance between middle portions of the four polylines, in the recorded
// plane. Input in metres, output in millimetres. Endpoint regions excluded.
#include <algorithm>
#include <cmath>
namespace {
struct Point {
    double x, y;
    Point operator-(Point b) const { return {x - b.x, y - b.y}; }
    Point operator*(double s) const { return {x * s, y * s}; }
    double dot(Point b) const { return x * b.x + y * b.y; }
    double sq() const { return dot(*this); }
    double cross(Point b) const { return x * b.y - y * b.x; }
};
Point at(const double *curve, int j) {
    return {curve[j * 2] * 1000., curve[j * 2 + 1] * 1000.};
}
double distance(Point delta, Point d) {
    double u = delta.dot(d) / std::max(1.e-14, d.sq());
    return (delta - d * std::clamp(u, 0., 1.)).sq();
}
double pair(const double *first, const double *second) {
    double best = 1.e100;
    for (int j = 2; j < 13; j++) {
        const Point a = at(first, j), b = at(first, j + 1), u = b - a;
        for (int k = 2; k < 13; k++) {
            const Point c = at(second, k), d = at(second, k + 1), v = d - c;
            const double norm = u.cross(v), h = (c - a).cross(v), t = (c - a).cross(u);
            if (norm != 0. && h * norm >= 0. && t * norm >= 0. && (h - norm) * norm <= 0. &&
                (t - norm) * norm <= 0.)
                return 0.;
            best = std::min({best, distance(a - c, v), distance(b - c, v), distance(c - a, u),
                             distance(d - a, u)});
        }
    }
    return std::sqrt(best);
}
} // namespace
extern "C" int rf_separation(int frames, const double *curves, double *out) {
    if (frames < 1 || frames > 3000 || !curves || !out)
        return 1;
    for (int t = 0; t < frames; ++t) {
        int count = 0;
        for (int i = 0; i < 4; i++)
            for (int j = i + 1; j < 4; j++)
                out[t * 6 + count++] = pair(curves + 32 * (t * 4 + i), curves + 32 * (t * 4 + j));
    }
    return 0;
}
