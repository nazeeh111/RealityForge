// Beam search for projected, nearly inextensible leads. Hypotheses begin
// at one plug, pass through 14 latent vertices and close on the common hub.
// No access to a reference curve or to later video frames.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace {
constexpr int Segments = 15, Headings = 90, Trials = 4;
constexpr double pi = 3.141592653589793;
struct P {
    double x, y;
    P operator+(P p) const { return {x + p.x, y + p.y}; }
    P operator-(P p) const { return {x - p.x, y - p.y}; }
    P operator*(double a) const { return {a * x, a * y}; }
    double square() const { return x * x + y * y; }
    double norm() const { return std::sqrt(square()); }
};

P at(const double *v, int i) {
    return {v[2 * i], v[2 * i + 1]};
}
struct Path {
    P last;
    int direction, parent;
    double benefit;
};
bool better(const Path &a, const Path &b) {
    if (a.benefit != b.benefit)
        return a.benefit > b.benefit;
    if (a.parent != b.parent)
        return a.parent < b.parent;
    return a.direction < b.direction;
}
struct Image {
    int width, height;
    const double *map;
    const float *values;
    const double *ends;
    double score(P p) const {
        // No evidence from printed or reflective socket labels.
        for (int i = 0; i < 5; i++) {
            P d = p - at(ends, i);
            if (std::abs(d.x) < .079 && std::abs(d.y) < .079)
                return .25;
        }
        const double x = p.x, y = p.y;
        P v = at(map, 0) + at(map, 1) * x + at(map, 2) * y + at(map, 3) * (x * y) +
              at(map, 4) * (x * x) + at(map, 5) * (y * y);
        if (!(v.x >= 1 && v.y >= 1 && v.x < width - 2 && v.y < height - 2))
            return -1.;
        const int i = int(v.x + .5), j = int(v.y + .5);
        return values[i + width * j];
    }
    double segment(P p, P step) const {
        double s = 0.;
        for (int k = 0; k < 10; k++)
            s += score(p + step * ((k + .5) * .1));
        return s * .1;
    }
};

int trace(const Image &im, int curve, int budget, const double *prior, double length, double bend,
          double trust, double *dest, double *merit) {
    P source = at(im.ends, 1 + curve), goal = at(im.ends, 0);
    const double step = length / Segments, unit = 2 * pi / Headings;
    P moves[Headings];
    for (int j = 0; j < Headings; j++)
        moves[j] = {step * std::cos(unit * j), step * std::sin(unit * j)};
    std::vector<Path> states[Segments + 1];
    states[0].push_back({source, 0, -1, 0.});
    for (int i = 1; i <= Segments; i++) {
        auto &old = states[i - 1], &current = states[i];
        std::vector<Path> candidates;
        const int left = Segments - i;
        for (int k = 0; k < int(old.size()); k++) {
            const Path &p = old[k];
            if (left == 0) {
                P d = goal - p.last;
                const double ratio = d.norm() / step;
                if (ratio < .45 || ratio > 1.55)
                    continue;
                const double turn =
                    std::remainder(std::atan2(d.y, d.x) - unit * p.direction, 2 * pi);
                if (std::abs(turn) > 1.8)
                    continue;
                const double error = ratio - 1.;
                const double benefit =
                    p.benefit + im.segment(p.last, d) - bend * turn * turn - 20. * error * error;
                candidates.push_back({goal, 0, k, benefit});
                continue;
            }
            const int start = i == 1 ? 0 : -16, stop = i == 1 ? Headings - 1 : 16;
            for (int change = start; change <= stop; change++) {
                const int h = (p.direction + change + Headings) % Headings;
                const P point = p.last + moves[h], remain = goal - point;
                if (point.x < 0 || point.x > 1.2 || point.y < 0 || point.y > 1.68)
                    continue;
                if (remain.norm() > (left + .3) * step)
                    continue;
                if (left == 1 && remain.norm() < .65 * step)
                    continue;
                const double angle = i == 1 ? 0. : unit * change;
                const double gap = (point - at(prior, Segments - i)).square();
                double gain = im.segment(p.last, moves[h]) - bend * angle * angle -
                              trust * std::min(1., gap / .0036);
                // Prefer a feasible continuation near the terminal socket.
                const double strain = std::max(0., remain.norm() / step - left);
                gain -= 2. * strain * strain;
                candidates.push_back({point, h, k, p.benefit + gain});
            }
        }
        if (candidates.empty())
            return 0;
        std::sort(candidates.begin(), candidates.end(), better);
        if (!left) {
            current = std::move(candidates);
            break;
        }
        std::unordered_set<int> bins;
        for (const Path &p : candidates) {
            const int cell = (int(p.last.x * 90) * 256 + int(p.last.y * 90)) * 32 +
                             (p.direction + 1) % Headings / 3;
            if (bins.insert(cell).second)
                current.push_back(p);
            if (int(current.size()) >= budget)
                break;
        }
    }
    int count = 0;
    for (int end = 0; end < int(states[Segments].size()) && count < Trials; end++) {
        P route[Segments + 1];
        int key = end;
        for (int h = Segments; h >= 0; h--) {
            const Path &s = states[h][key];
            route[Segments - h] = s.last;
            key = s.parent;
        }
        bool distinct = true;
        for (int q = 0; q < count; q++) {
            double distance = 0.;
            for (int i = 1; i < Segments; i++)
                distance += (route[i] - at(dest, q * (Segments + 1) + i)).norm();
            if (distance < .010 * (Segments - 1))
                distinct = false;
        }
        if (!distinct)
            continue;
        for (int i = 0; i <= Segments; i++) {
            dest[2 * (count * (Segments + 1) + i)] = route[i].x;
            dest[2 * (count * (Segments + 1) + i) + 1] = route[i].y;
        }
        merit[count++] = states[Segments][end].benefit;
    }
    return count;
}
} // namespace

extern "C" int rf_ribbon(int width, int height, int curve, int budget, const double *map,
                         const float *values, const double *ends, const double *prior,
                         double length, double bend, double trust, double *dest, double *merit) {
    if (!map || !values || !ends || !prior || !dest || !merit || curve < 0 || curve >= 4 ||
        budget < 8 || budget > 2048 || width < 10 || height < 10 || width > 4096 ||
        height > 4096 || !(length >= .1 && length <= 3.) || !(bend >= 0. && bend <= 10.) ||
        !(trust >= 0. && trust <= 5.))
        return -1;
    for (int i = 0; i < 10; i++)
        if (!(std::abs(ends[i]) <= 10.))
            return -2;
    for (int i = 0; i < 32; i++)
        if (!(std::abs(prior[i]) <= 10.))
            return -3;
    for (int i = 0; i < width * height; i++)
        if (!std::isfinite(values[i]))
            return -4;
    return trace({width, height, map, values, ends}, curve, budget, prior, length, bend, trust,
                 dest, merit);
}
