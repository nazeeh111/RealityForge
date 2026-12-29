// Independent, double-precision planar mass-spring control for parameter
// selection. The optional benchmark separately executes the source authors'
// tensor implementation with the selected settings. See docs/board.md.
#include <algorithm>
#include <cmath>

namespace {
constexpr int Count = 16, Cables = 4;
constexpr double Dt = .001, Mass = .002, G = 9.81;
struct XY {
    double x, y;
    XY operator+(XY p) const { return {x + p.x, y + p.y}; }
    XY operator-(XY p) const { return {x - p.x, y - p.y}; }
    XY operator*(double a) const { return {a * x, a * y}; }
    double mag() const { return std::sqrt(x * x + y * y); }
};
XY point(const double *x, int i) {
    return {x[2 * i], x[2 * i + 1]};
}
struct Edge {
    int i, j;
    double length;
};
struct Node {
    int id;
    double distance;
};

struct Spring {
    double elastic, viscous, attenuate, floor, range;
    XY p[Count], v[Count];
    int links;
    Edge graph[Count * (Count - 1) / 2];
    bool initialize(const double *poses, const double *material) {
        elastic = material[0];
        viscous = material[1];
        attenuate = Mass / (Mass + Dt * material[2]);
        floor = material[3] * G * Dt;
        range = material[4];
        if (!(elastic > 0 && viscous >= 0 && attenuate > 0 && attenuate <= 1 && floor >= 0 &&
              range >= 1 && range <= 4))
            return false;
        double spacing = 0.;
        for (int j = 0; j < Count; ++j) {
            p[j] = point(poses, j);
            v[j] = (point(poses, Count * Cables + j) - p[j]) * 4.;
            if (j)
                spacing += (p[j] - p[j - 1]).mag();
        }
        const double threshold = spacing * range / (Count - 1);
        bool adjacent[Count][Count] = {};
        for (int i = 0; i < Count; ++i) {
            Node order[Count];
            for (int j = 0; j < Count; ++j)
                order[j] = {j, (p[j] - p[i]).mag()};
            std::sort(order, order + Count, [](Node a, Node b) {
                return a.distance == b.distance ? a.id < b.id : a.distance < b.distance;
            });
            int taken = 0;
            for (Node u : order) {
                if (i == u.id)
                    continue;
                if (taken++ >= 6 || u.distance >= threshold)
                    break;
                adjacent[i][u.id] = true;
            }
        }
        links = 0;
        for (int i = 0; i < Count; ++i)
            for (int j = i + 1; j < Count; ++j)
                if (j == i + 1 || adjacent[i][j] || adjacent[j][i])
                    graph[links++] = {i, j, (p[i] - p[j]).mag()};
        return true;
    }

    bool advance(const double *cmd) {
        XY a = p[0], b = p[Count - 1];
        XY da = (point(cmd, 0) - a) * .004, db = (point(cmd, 1) - b) * .004;
        for (int tick = 1; tick <= 250; ++tick) {
            XY force[Count] = {};
            for (int k = 0; k < links; ++k) {
                const Edge &e = graph[k];
                XY d = p[e.j] - p[e.i];
                double len = std::max(d.mag(), 1.e-6);
                XY f = d * (elastic * (len - e.length) / len) + (v[e.j] - v[e.i]) * viscous;
                force[e.i] = force[e.i] + f;
                force[e.j] = force[e.j] - f;
            }
            for (int j = 1; j < Count - 1; ++j) {
                XY next = (v[j] + force[j] * (Dt / Mass)) * attenuate;
                v[j] = next * std::max(0., 1. - floor / (next.mag() + .02));
                p[j] = p[j] + v[j] * Dt;
                if (!(std::abs(p[j].x) < 10 && std::abs(p[j].y) < 10))
                    return false;
            }
            p[0] = a + da * tick;
            p[Count - 1] = b + db * tick;
            v[0] = da * (1. / Dt);
            v[Count - 1] = db * (1. / Dt);
        }
        return true;
    }
};
} // namespace

extern "C" int rf_spring(int frames, const double *input, const double *ends,
                         const double *material, double *result) {
    if (frames < 3 || frames > 3000 || !input || !ends || !material || !result)
        return 1;
    for (int j = 0; j < 4 * Count * Cables; ++j)
        result[j] = input[j];
    for (int i = 0; i < Cables; ++i) {
        Spring s{};
        if (!s.initialize(input + 2 * i * Count, material + 5 * i))
            return 2;
        for (int k = 1; k < frames; ++k) {
            int row = k * Cables + i;
            if (!s.advance(ends + 4 * row))
                return 3;
            if (k == 1)
                continue;
            for (int j = 0; j < Count; ++j) {
                result[2 * (row * Count + j)] = s.p[j].x;
                result[2 * (row * Count + j) + 1] = s.p[j].y;
            }
        }
    }
    return 0;
}
