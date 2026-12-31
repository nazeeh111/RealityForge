// A frame-at-a-time receiver for the 100 Hz four-grip sensor program.
// Input is a strictly ordered line stream. Retains 121 frames for the
// delay design and no future data. The frozen native kernel advances one
// tick at a time from its last two complete (including hidden) poses.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" int rf_solve(int, int, int, int, const double *, const double *, const double *,
                        const double *, const double *, const double *, double *, double *);

namespace {
using Values = std::vector<double>;
constexpr int History = 121, Members = 4;
constexpr double dt = .01;
struct V {
    double x = 0, y = 0, z = 0;
    V operator+(V q) const { return {x + q.x, y + q.y, z + q.z}; }
    V operator-(V q) const { return {x - q.x, y - q.y, z - q.z}; }
    V operator*(double s) const { return {x * s, y * s, z * s}; }
    double length() const { return std::sqrt(x * x + y * y + z * z); }
    V limit(double bound) const {
        return *this * std::min(1., bound / std::max(1.e-9, length()));
    }
};
using Pose = std::vector<V>;

void require(bool ok, const std::string &why) {
    if (!ok)
        throw std::runtime_error(why);
}
int integer(std::istream &in, int lo, int hi) {
    int z = 0;
    require(bool(in >> z) && z >= lo && z <= hi, "invalid count, tick or marker ID");
    return z;
}
double value(std::istream &in, double cap = 1e12) {
    double v = 0;
    require(bool(in >> v) && std::isfinite(v) && std::abs(v) <= cap,
            "missing or invalid number");
    return v;
}
Values vector(std::istream &in, int n) {
    Values v(n);
    for (auto &z : v)
        z = value(in);
    return v;
}
V position(std::istream &in) {
    return {value(in, 100), value(in, 100), value(in, 100)};
}
void end(std::istream &in) {
    in >> std::ws;
    require(in.eof(), "surplus data");
}
V vec(const Values &a, int i) {
    return {a[3 * i], a[3 * i + 1], a[3 * i + 2]};
}
void set(Values &a, int i, V v) {
    a[3 * i] = v.x;
    a[3 * i + 1] = v.y;
    a[3 * i + 2] = v.z;
}
struct Basis {
    double c = 1, s = 0;
    Basis(const Pose &p, int a, int b, bool yaw = true) {
        if (!yaw)
            return;
        V chord = p[b] - p[a];
        double l = std::hypot(chord.x, chord.y);
        if (l > 1e-10) {
            c = chord.x / l;
            s = chord.y / l;
        }
    }
    V local(V v) const { return {v.x * c + v.y * s, -v.x * s + v.y * c, v.z}; }
    V global(V v) const { return {v.x * c - v.y * s, v.x * s + v.y * c, v.z}; }
};

struct Member {
    int n, ne, nb;
    Values scene, mass, links, bends, state, control, out, flags;
    void read(std::istream &in, const std::array<Pose, History> &history, int a, int b) {
        int count = int(history[0].size());
        n = integer(in, count, 96);
        ne = integer(in, 0, 480);
        nb = integer(in, 0, 320);
        scene = vector(in, 12);
        require(scene[0] == 1, "only a one-substep program can be streamed");
        scene.insert(scene.begin(), dt);
        scene.push_back(a);
        scene.push_back(b);
        mass = vector(in, n);
        links = vector(in, ne * 5);
        bends = vector(in, nb * 8);
        state.resize(6 * n);
        for (int f = 0; f < 2; f++)
            for (int j = 0; j < n; j++)
                set(state, f * n + j, j < count ? history[f][j] : position(in));
        control.resize(12 * n);
        out.resize(9 * n);
        flags.resize(3 * n);
        // Let the batch kernel check inclusive bounds and integer model
        // indices. It does no time advances for a two-pose validation.
        solve(2);
    }
    void solve(int frames) {
        const int code =
            rf_solve(n, frames, ne, nb, scene.data(), state.data(), control.data(), mass.data(),
                     links.data(), bends.data(), out.data(), flags.data());
        require(code == 0, "mechanics refused the frame, code " + std::to_string(code));
    }
    void step(const std::array<int, 4> &grip, const std::array<V, 4> &drive) {
        for (int j = 0; j < 4; j++) {
            int i = 4 * (2 * n + grip[j]);
            control[i] = 1.;
            control[i + 1] = drive[j].x;
            control[i + 2] = drive[j].y;
            control[i + 3] = drive[j].z;
        }
        solve(3);
        std::copy(out.begin() + 3 * n, out.end(), state.begin());
    }
    V point(int i) const { return vec(state, n + i); }
};

// Quadratic form of the calibrated raw innovations. Restricting the
// readout to observed variables needs just one small principal solve.
// No inferred innovation is ever written back to receiver history.
struct Quadratic {
    int d = 0;
    Values precision;

    void solve(int phase, const std::vector<int> &absent, Values &raw) const {
        const int m = int(absent.size());
        const double *p = precision.data() + phase * d * d;
        Values l(m * m), x(m);
        for (int i = 0; i < m; i++) {
            const double *row = p + d * absent[i];
            for (int j = 0; j <= i; j++) {
                double s = row[absent[j]];
                for (int q = 0; q < j; q++)
                    s -= l[i * m + q] * l[j * m + q];
                if (i == j) {
                    require(s > 1e-14 && std::isfinite(s), "invalid calibration matrix");
                    l[i * m + j] = std::sqrt(s);
                } else {
                    l[i * m + j] = s / l[j * m + j];
                }
            }
            double v = 0;
            for (int j = 0; j < d; j++)
                v -= row[j] * raw[j];
            for (int j = 0; j < i; j++)
                v -= l[i * m + j] * x[j];
            x[i] = v / l[i * m + i];
        }
        for (int i = m - 1; i >= 0; i--) {
            double v = x[i];
            for (int j = i + 1; j < m; j++)
                v -= l[j * m + i] * raw[absent[j]];
            raw[absent[i]] = v / l[i * m + i];
        }
    }

    void read(std::istream &in, int k) {
        d = k * 12;
        precision = vector(in, k * d * d);
        std::vector<int> all;
        for (int i = 0; i < d; i++)
            all.push_back(i);
        for (int phase = 0; phase < k; phase++) {
            const double *p = precision.data() + phase * d * d;
            for (int i = 0; i < d; i++)
                for (int j = 0; j <= i; j++)
                    require(std::abs(p[i * d + j]) <= 1.00000001 &&
                                std::abs(p[i * d + j] - p[j * d + i]) <= 1e-12,
                            "asymmetric or unscaled calibration matrix");
            Values zero(d);
            solve(phase, all, zero);
        }
    }
};

struct Edge {
    int a, b;
    double rest;
};
struct Receiver {
    int n, k, features;
    std::array<int, 4> grip;
    std::vector<int> sensors, degree;
    std::vector<bool> fixed;
    std::vector<Edge> spans;
    std::array<Member, Members> group;
    std::array<Pose, History> history;
    std::array<V, History> innovations;
    std::array<V, History> expected;
    std::array<int, History> stamp{};
    Quadratic form;
    bool timed;
    Pose previous;
    Values weights, center, scale, coef, offset, lift;
    std::string kind;
    bool yaw;

    explicit Receiver(std::istream &in) {
        std::string tag;
        in >> tag;
        timed = tag == "RF-ARRIVALS-1";
        require(timed || tag == "RF-CYCLE-1", "unknown model format");
        n = integer(in, 10, 36);
        k = integer(in, 3, 6);
        fixed.assign(n, false);
        for (int &i : grip) {
            i = integer(in, 0, n - 1);
            require(!fixed[i], "duplicate grip");
            fixed[i] = true;
        }
        for (int j = 0; j < k; j++) {
            int i = integer(in, 0, n - 1);
            require(!fixed[i] && std::find(sensors.begin(), sensors.end(), i) == sensors.end(),
                    "invalid sensor set");
            sensors.push_back(i);
        }
        degree.resize(n);
        std::vector<int> root(n);
        for (int j = 0; j < n; j++)
            root[j] = j;
        for (int j = 0; j < n - 1; j++) {
            int a = integer(in, 0, n - 1), b = integer(in, 0, n - 1);
            int left = root[a], right = root[b];
            require(left != right, "cyclic graph");
            for (int &v : root)
                if (v == left)
                    v = right;
            spans.push_back({a, b, 0});
            degree[a]++;
            degree[b]++;
        }
        for (auto &e : spans) {
            e.rest = value(in, 100);
            require(e.rest > 0, "nonpositive span length");
        }
        for (auto &p : history)
            p.resize(n);
        for (int j = 0; j < 2; j++)
            for (V &v : history[j])
                v = position(in);
        previous = history[1];
        weights = vector(in, Members);
        double sum = 0;
        for (auto z : weights) {
            require(z >= 0, "negative weight");
            sum += z;
        }
        require(std::abs(sum - 1.) < 1e-9, "invalid weights");
        for (auto &m : group)
            m.read(in, history, grip[0], grip[3]);
        in >> kind;
        require(kind == "driver" || kind == "state" || kind == "contrast" || kind == "raw",
                "unknown regression");
        yaw = integer(in, 0, 1) != 0;
        features = integer(in, 1, 2048);
        int size = 102 + (yaw ? 0 : 3) + (kind == "driver" ? 0 : n * 6) +
                   ((kind == "contrast" || kind == "raw") ? n * 3 * Members : 0);
        require(features == size, "inconsistent feature count");
        center = vector(in, features);
        scale = vector(in, features);
        for (double x : scale)
            require(x > 0, "nonpositive regression scale");
        coef = vector(in, features * 3 * n);
        offset = vector(in, 3 * n);
        lift = vector(in, k * 12 * k * 3 * n);
        if (timed)
            form.read(in, k);
        end(in);
    }

    const Pose &at(int t) const { return history[std::max(0, t) % History]; }
    std::array<V, 3> shape(int t) const {
        const Pose &p = at(t);
        return {p[grip[2]] - p[grip[1]], p[grip[1]] - p[grip[0]], p[grip[3]] - p[grip[2]]};
    }
    void project(Pose &p) const {
        Pose delta(n);
        for (int it = 0; it < 5; it++) {
            std::fill(delta.begin(), delta.end(), V{});
            for (const auto &e : spans) {
                V v = p[e.b] - p[e.a];
                int mobile = 2 - int(fixed[e.a]) - int(fixed[e.b]);
                V correction =
                    v * ((1. - e.rest / std::max(1e-8, v.length())) / std::max(1, mobile));
                delta[e.a] = delta[e.a] + correction;
                delta[e.b] = delta[e.b] - correction;
            }
            for (int i = 0; i < n; i++)
                if (!fixed[i])
                    p[i] = p[i] + delta[i] * (.9 / degree[i]);
        }
    }
    Pose correct(int frame) const {
        const Pose &current = at(frame);
        V middle = (current[grip[0]] + current[grip[3]]) * .5;
        Basis basis(current, grip[0], grip[3], yaw);
        Values f;
        f.reserve(features);
        auto push = [&](V v) {
            V z = basis.local(v);
            f.push_back(z.x);
            f.push_back(z.y);
            f.push_back(z.z);
        };
        auto q = shape(frame);
        for (auto v : q)
            push(v);
        for (auto lag : {2, 5, 10, 16, 24, 33, 45, 58, 75, 95, 120})
            for (int i : {grip[1], grip[2]})
                push(current[i] - at(frame - lag)[i]);
        for (auto lag : {10, 28, 60}) {
            auto old = shape(frame - lag);
            for (int i = 0; i < 3; i++)
                push(q[i] - old[i]);
        }
        if (!yaw)
            push(middle);
        if (kind != "driver") {
            for (V v : current)
                push(v - middle);
            for (int i = 0; i < n; i++)
                push(current[i] - at(frame - 6)[i]);
            if (kind != "state")
                for (const auto &m : group)
                    for (int i = 0; i < n; i++)
                        push(m.point(i) - (kind == "contrast" ? current[i] : middle));
        }
        require(int(f.size()) == features, "wrong feature layout");
        Values diff = offset;
        for (int j = 0; j < features; j++) {
            const double x = std::clamp((f[j] - center[j]) / scale[j], -5., 5.);
            for (int u = 0; u < 3 * n; u++)
                diff[u] += x * coef[j * 3 * n + u];
        }
        Pose y = current;
        for (int i = 0; i < n; i++)
            if (!fixed[i])
                y[i] = y[i] + basis.global(vec(diff, i)).limit(.14) *
                                  (1. - std::exp(-(frame - 1) / 9.));
        project(y);
        return y;
    }
    void receive(int f, std::istream &line) {
        const int count = integer(line, 0, std::min(f - 2, 9 * k));
        for (int j = 0; j < count; j++) {
            const int s = integer(line, std::max(2, f - 9 * k), f - 1);
            const int slot = s % History;
            const int site = integer(line, 0, n - 1);
            require(site == sensors[(s - 2) % k], "wrong sensor ID");
            require(stamp[slot] != s, "duplicate reading");
            // Always subtract the prediction made for the acquisition tick.
            const Basis b(at(s), grip[0], grip[3]);
            innovations[slot] = b.local(position(line) - expected[slot]);
            stamp[slot] = s;
        }
    }
    bool design(int f, Values &features0) const {
        Values raw(k * 12);
        std::vector<int> absent;
        int known = 0;
        int j = 0;
        for (int lag : {0, 1, 3, 8})
            for (int i = 0; i < k; i++, j++) {
                int s = f - 1 - i - lag * k;
                if (s < 2)
                    continue;
                if (timed && stamp[s % History] != s) {
                    for (int a = 0; a < 3; a++)
                        absent.push_back(j * 3 + a);
                } else {
                    set(raw, j, innovations[s % History]);
                    known++;
                }
            }
        if (known == 0 && timed)
            return false;
        if (!absent.empty())
            form.solve(f % k, absent, raw);
        for (int i = 0; i < k; i++) {
            V a = vec(raw, i), b = vec(raw, i + k), c = vec(raw, i + 2 * k),
              d = vec(raw, i + 3 * k);
            set(features0, i, a);
            set(features0, k + i, a - b);
            set(features0, 2 * k + i, b - c);
            set(features0, 3 * k + i, c - d);
        }
        return true;
    }
    Pose step(int f, std::istream &line, bool measured) {
        require(integer(line, 2, 19999) == f, "out-of-sequence drive");
        std::array<V, 4> drive;
        for (auto &v : drive)
            v = position(line);
        V chord = drive[3] - drive[0];
        require(std::hypot(chord.x, chord.y) > 1.e-8, "horizontal grip direction undefined");
        if (measured && timed) {
            receive(f, line);
        } else if (measured && f >= 3) {
            require(integer(line, 2, 19999) == f - 1, "wrong reading time");
            int site = integer(line, 0, n - 1);
            require(site == sensors[(f - 3) % k], "wrong sensor ID");
            Basis b(at(f - 1), grip[0], grip[3]);
            innovations[(f - 1) % History] = b.local(position(line) - previous[site]);
        }
        end(line);
        Pose &current = history[f % History];
        std::fill(current.begin(), current.end(), V{});
        for (int j = 0; j < Members; j++) {
            group[j].step(grip, drive);
            for (int i = 0; i < n; i++)
                current[i] = current[i] + group[j].point(i) * weights[j];
        }
        for (int j = 0; j < 4; j++)
            current[grip[j]] = drive[j];
        previous = correct(f); // before measurement fusion
        if (!measured)
            return previous;
        if (timed)
            expected[f % History] = previous[sensors[(f - 2) % k]];
        Basis basis(current, grip[0], grip[3]);
        Values features0(12 * k);
        if (!design(f, features0))
            return previous;
        Values change(3 * n);
        for (int j = 0; j < 12 * k; j++)
            for (int a = 0; a < 3 * n; a++)
                change[a] += features0[j] * lift[((f % k) * 12 * k + j) * 3 * n + a];
        Pose result = previous;
        for (int i = 0; i < n; i++)
            if (!fixed[i])
                result[i] = result[i] + basis.global(vec(change, i)).limit(.20);
        project(result);
        return result;
    }
};

void output(int f, const Pose &q) {
    for (V v : q)
        require(v.length() < 1000, "unstable output");
    std::cout << f * dt;
    for (V v : q)
        std::cout << ',' << v.x << ',' << v.y << ',' << v.z;
    std::cout << '\n' << std::flush;
}
} // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 2 || (argc == 3 && std::string(argv[2]) == "--open"),
                "usage: build/stream MODEL.rfs [--open]");
        std::ifstream model(argv[1]);
        if (!model)
            throw std::runtime_error("could not open model");
        Receiver receiver(model);
        std::cout << std::setprecision(17) << "time_s";
        for (int j = 0; j < receiver.n; j++)
            for (char axis : std::string("xyz"))
                std::cout << ',' << j << '.' << axis;
        std::cout << '\n';
        output(0, receiver.at(0));
        output(1, receiver.at(1));
        std::string record;
        int f = 2;
        while (std::getline(std::cin, record)) {
            require(record.size() <= (receiver.timed ? 16384u : 4096u), "oversized input");
            std::istringstream line(record);
            output(f, receiver.step(f, line, argc == 2));
            ++f;
        }
        require(f > 2 && std::cin.eof(), "missing input frames");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Stream stopped: " << e.what() << '\n';
        return 1;
    }
}
