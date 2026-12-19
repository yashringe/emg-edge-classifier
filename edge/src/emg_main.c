/*
 * emg_infer: classify consecutive EMG windows read as text.
 *
 * Input: one sample per line, exactly n_ch finite floats separated by spaces.
 * Every EMG_WIN lines form one window. Blank lines and lines starting with '#'
 * are skipped. Malformed input (too few or too many values, NaN, infinity,
 * lines longer than the buffer) stops the program with status 1 instead of
 * being guessed at.
 *
 * The model is loaded only if its SHA-256 matches the digest file. A mismatch
 * exits with status 3 and nothing is classified.
 */
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "emg_model.h"

static void usage(void) {
    fprintf(stderr, "usage: emg_infer -m model.bin -d model.sha256 [-i samples.txt]\n");
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *digest_path = NULL;
    const char *input_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
            digest_path = argv[++i];
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            input_path = argv[++i];
        } else {
            usage();
            return 1;
        }
    }
    if (model_path == NULL || digest_path == NULL) {
        usage();
        return 1;
    }

    emg_model model;
    emg_status st = emg_model_load(model_path, digest_path, &model);
    if (st == EMG_ERR_DIGEST) {
        fprintf(stderr, "refusing to load %s: SHA-256 does not match %s\n", model_path, digest_path);
        return 3;
    }
    if (st != EMG_OK) {
        fprintf(stderr, "cannot load model %s (status %d)\n", model_path, (int)st);
        return 2;
    }

    FILE *in = stdin;
    if (input_path != NULL) {
        in = fopen(input_path, "r");
        if (in == NULL) {
            fprintf(stderr, "cannot open %s\n", input_path);
            return 2;
        }
    }

    static float window[EMG_WIN * EMG_MAX_CH];
    const uint32_t nch = model.n_ch;
    size_t filled = 0;
    size_t window_index = 0;
    char line[1024];
    int status = 0;

    size_t line_no = 0;
    while (fgets(line, sizeof line, in) != NULL) {
        line_no++;
        size_t n = strlen(line);
        if (n == sizeof line - 1 && line[n - 1] != '\n' && !feof(in)) {
            fprintf(stderr, "line %zu: longer than %zu characters\n", line_no, sizeof line - 2);
            status = 1;
            goto done;
        }
        if (line[0] == '\n' || line[0] == '\r' || line[0] == '#' || line[0] == '\0') continue;

        char *p = line;
        for (uint32_t c = 0; c < nch; c++) {
            char *end = NULL;
            float v = strtof(p, &end);
            if (end == p) {
                fprintf(stderr, "line %zu: expected %u values\n", line_no, (unsigned)nch);
                status = 1;
                goto done;
            }
            if (!isfinite(v)) {
                fprintf(stderr, "line %zu: value %u is not a finite number\n", line_no, (unsigned)c + 1);
                status = 1;
                goto done;
            }
            window[filled * nch + c] = v;
            p = end;
        }
        while (isspace((unsigned char)*p)) p++;
        if (*p != '\0') {
            fprintf(stderr, "line %zu: more than %u values\n", line_no, (unsigned)nch);
            status = 1;
            goto done;
        }
        filled++;

        if (filled == EMG_WIN) {
            float logits[EMG_MAX_OUT];
            int label = EMG_UNKNOWN;
            float prob = 0.0f;
            emg_classify(&model, window, logits, &label, &prob);
            printf("window %zu label %d prob %.4f\n", window_index, label, (double)prob);
            window_index++;
            filled = 0;
        }
    }

done:
    if (in != stdin) fclose(in);
    if (status == 0 && filled > 0) {
        fprintf(stderr, "warning: %zu trailing samples ignored\n", filled);
    }
    return status;
}
