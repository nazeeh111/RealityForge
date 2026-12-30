// Branch at the current state. Reuse the exact slider history and tangent
// continuation, not just the last rendered positions. Each action starts
// with the same previous state for a given (law, side) hypothesis.
#include "buckle.cpp"

extern "C" int rf_options(int steps, int actions, int iterations, int law, int side,
                          const double *start, const double *drives, const double *settings,
                          const double *futures, double *out, double *maximum) {
    if (steps < 2 || steps > 2992 || actions < 1 || actions > 31 || iterations < 1 ||
        iterations > 60 || law < 0 || law > 2 || side < -1 || side > 1 || !start || !drives ||
        !settings || !futures || !out || !maximum)
        return 1;
    for (int i = 0; i < 64; i++)
        if (!(absd(start[i]) < 100.))
            return 4;
    for (int i = 0; i < 8; i++)
        if (!(absd(settings[i]) < 1.e8))
            return 2;
    for (int i = 0; i < 6 * steps; i++)
        if (!(absd(drives[i]) < 100.))
            return 3;
    for (int i = 0; i < 6 * actions * 8; i++)
        if (!(absd(futures[i]) < 100.))
            return 3;
    Rod current{};
    current.n = 15;
    current.law = law;
    if (!current.prepare(start + 32, settings))
        return 5;
    double before = 0., pose[32], trace[6], events[9];
    for (int step = 0; step < steps; step++) {
        const double *drive = drives + 6 * step;
        if (step < 2) {
            const double *x = start + 32 * step;
            if ((read(drive, 0) - read(x, 0)).sq() > 1.e-16 ||
                (read(drive, 1) - read(x, 15)).sq() > 1.e-16)
                return 6;
            for (int j = 0; j < 32; j++)
                pose[j] = x[j];
        } else {
            for (double &d : events)
                d = 0.;
            if (tick(current, drive, iterations, side, pose, trace, events))
                return 7;
            before = bigger(before, trace[4]);
        }
    }
    for (int a = 0; a < actions; a++) {
        Rod fork = current;
        double *x = out + 9 * 32 * a;
        for (int i = 0; i < 32; i++)
            x[i] = pose[i];
        double strain = 0.;
        for (int j = 0; j < 8; j++) {
            for (double &d : events)
                d = 0.;
            if (tick(fork, futures + (a * 8 + j) * 6, iterations, side, x + (j + 1) * 32, trace,
                     events))
                return 7;
            strain = bigger(strain, trace[4]);
        }
        maximum[2 * a] = before;
        maximum[2 * a + 1] = strain;
    }
    return 0;
}
