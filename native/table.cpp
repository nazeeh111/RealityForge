// Optional 3D check for the planar recording. Use a model built by the
// upstream scene generator and stream only the five planar actuator poses.
// The solver's realized endpoints are deliberately NOT overwritten.
#include "plugin/elasticity/cable.h"
#include <mujoco/mujoco.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
constexpr int M = 5, N = 4, Steps = 500;
const char *names[M] = {"hub", "plug0", "plug1", "plug2", "plug3"};
struct Rig {
    int map[M][3];
    double origin[M][2];
    int id[N][15];
    int geom[N];

    bool setup(mjModel *m) {
        if (mj_version() != 316 || std::abs(m->opt.timestep - .0005) > 1.e-12 || m->nu != 15)
            return false;
        for (int j = 0; j < M; ++j) {
            const std::string label = names[j];
            auto root = mj_name2id(m, mjOBJ_BODY, names[j]);
            auto head = mj_name2id(m, mjOBJ_BODY, (label + "_mod").c_str());
            if (root < 0 || head < 0)
                return false;
            origin[j][0] = m->body_pos[3 * root];
            origin[j][1] = m->body_pos[3 * root + 1];
            for (int k = 0; k < 3; ++k) {
                map[j][k] = mj_name2id(m, mjOBJ_ACTUATOR,
                                       (label + "_" + std::string(1, "xyt"[k]) + "a").c_str());
                if (map[j][k] < 0)
                    return false;
            }
        }
        for (int k = 0; k < N; k++) {
            for (int j = 0; j < 15; j++) {
                std::string handle = "Wire" + std::to_string(k) + "B_";
                handle += j == 0 ? "first" : j == 14 ? "last" : std::to_string(j);
                id[k][j] = mj_name2id(m, mjOBJ_BODY, handle.c_str());
                if (id[k][j] < 0)
                    return false;
            }
            int tip = id[k][14];
            geom[k] = m->body_geomadr[tip];
            if (geom[k] < 0 || m->geom_type[geom[k]] != mjGEOM_CAPSULE)
                return false;
        }
        return true;
    }
    void interpolate(mjData *d, const double *a, const double *b, double f) const {
        for (int j = 0; j < M; j++)
            for (int k = 0; k < 3; k++) {
                int s = j * 3 + k;
                const double delta = k == 2 ? a[s] : a[s] - origin[j][k];
                // Do not wrap on each frame. The preprocessor supplies a
                // continuous angle relative to the initial module orientation.
                d->ctrl[map[j][k]] = delta + f * (b[s] - a[s]);
            }
    }
    void snapshot(mjModel *m, mjData *d, double *output) const {
        for (int k = 0; k < N; k++) {
            for (int j = 0; j < 15; j++)
                for (int axis = 0; axis < 3; axis++)
                    output[(16 * k + j) * 3 + axis] = d->xpos[3 * id[k][j] + axis];
            const double len = 2. * m->geom_size[3 * geom[k] + 1];
            for (int axis = 0; axis < 3; axis++)
                output[(16 * k + 15) * 3 + axis] =
                    d->xpos[3 * id[k][14] + axis] + len * d->xmat[9 * id[k][14] + axis * 3];
        }
    }
};
} // namespace

int main() {
    // The private MJCF goes through the pipe. No scene or texture file is needed.
    std::uint32_t bytes = 0;
    if (std::fread(&bytes, sizeof(bytes), 1, stdin) != 1 || bytes == 0 || bytes > 1024 * 1024)
        return 1;
    std::vector<char> xml(bytes + 1);
    if (std::fread(xml.data(), 1, bytes, stdin) != bytes)
        return 1;
    mujoco::plugin::elasticity::Cable::RegisterPlugin();
    char error[4096] = {};
    mjVFS files;
    mj_defaultVFS(&files);
    if (mj_addBufferVFS(&files, "scene.xml", xml.data(), int(xml.size())) != 0)
        return 2;
    mjModel *m = mj_loadXML("scene.xml", &files, error, sizeof(error));
    mj_deleteVFS(&files);
    if (!m) {
        std::fprintf(stderr, "Could not import model: %s\n", error);
        return 2;
    }
    Rig rig{};
    if (!rig.setup(m)) {
        std::fprintf(stderr, "Wrong MuJoCo model or version\n");
        return 3;
    }
    mjData *d = mj_makeData(m);
    double state[M * 3] = {}, next[M * 3], output[16 * N * 3];
    int steps = 0;
    for (int t = 0; t < 3000; t++) {
        auto size = std::fread(next, sizeof(double), M * 3, stdin);
        if (size == 0 && std::feof(stdin))
            break;
        if (size != M * 3)
            return 4;
        for (double x : next)
            if (!(std::abs(x) < 100.))
                return 5;
        if (t == 0)
            for (int i = 0; i < M * 3; i++)
                state[i] = next[i];
        const int n = t == 0 ? 300 : Steps;
        for (int k = 1; k <= n; k++) {
            rig.interpolate(d, state, next, double(k) / n);
            mj_step(m, d);
            ++steps;
        }
        // Positions in xmat and xpos are derived. Refresh them at the
        // end of the completed interval before exporting the observation.
        mj_kinematics(m, d);
        if (std::abs(d->time - steps * m->opt.timestep) > 1.e-8)
            return 6;
        for (int i = 0; i < mjNWARNING; i++)
            if (d->warning[i].number > 0)
                return 32 + i;
        rig.snapshot(m, d, output);
        for (double x : output)
            if (!(std::abs(x) < 10.))
                return 8;
        if (std::fwrite(output, sizeof(double), 16 * N * 3, stdout) != 16 * N * 3)
            return 9;
        for (int i = 0; i < M * 3; i++)
            state[i] = next[i];
    }
    mj_deleteData(d);
    mj_deleteModel(m);
    return 0;
}
