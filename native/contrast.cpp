// Contrast between a pixel and the weaker of two opposing flanks.
// Preserve thin dark or bright structures without a global exposure threshold.
// Only integer operations. Native and Wasm values must match exactly.
extern "C" int rf_contrast(int w, int h, int gap, int light, const unsigned char *input,
                           unsigned char *output) {
    if (w < 32 || h < 32 || w > 4096 || h > 4096 || !input || !output || input == output ||
        gap < 1 || gap > 15 || light < 0 || light > 1)
        return 1;
    const int offsets[] = {gap, w * gap, (w + 1) * gap, (w - 1) * gap};
    const int sign = light ? -1 : 1;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int i = y * w + x;
            int peak = 0;
            if (x >= gap && y >= gap && x < w - gap && y < h - gap) {
                for (int d : offsets) {
                    const int a = sign * (input[i - d] - input[i]);
                    const int b = sign * (input[i + d] - input[i]);
                    const int z = a < b ? a : b;
                    peak = peak > z ? peak : z;
                }
            }
            const int shade = 230 - 3 * peak;
            output[i] = static_cast<unsigned char>(shade > 20 ? shade : 20);
        }
    return 0;
}
