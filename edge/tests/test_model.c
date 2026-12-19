/*
 * Tests for the C runtime.
 *
 * usage: test_model MODEL.bin MODEL.sha256 WINDOWS.txt EXPECTED.txt SCRATCH_DIR
 *
 * WINDOWS.txt and EXPECTED.txt are written by the Python pipeline, so this
 * also checks that the C code agrees with the reference implementation.
 */
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "emg_model.h"
#include "emg_sha256.h"

static int failures = 0;

#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            failures++;                                                   \
        }                                                                 \
    } while (0)

static uint8_t *read_all(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    uint8_t *buf = malloc(size > 0 ? (size_t)size : 1);
    if (buf == NULL) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)size, f);
    fclose(f);
    *len = got;
    return buf;
}

static int write_all(const char *path, const uint8_t *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (f == NULL) return 0;
    size_t put = fwrite(data, 1, len, f);
    fclose(f);
    return put == len;
}

static void test_sha256(void) {
    char hex[65];

    emg_sha256_hex((const uint8_t *)"", 0, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "sha256 of empty input");

    emg_sha256_hex((const uint8_t *)"abc", 3, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "sha256 of abc");

    const char *two_block = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    emg_sha256_hex((const uint8_t *)two_block, strlen(two_block), hex);
    CHECK(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0,
          "sha256 of 56-byte message (padding crosses a block)");

    uint8_t million[1000000];
    memset(million, 'a', sizeof million);
    emg_sha256_hex(million, sizeof million, hex);
    CHECK(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0,
          "sha256 of one million 'a'");
}

static void test_features(void) {
    emg_model m;
    memset(&m, 0, sizeof m);
    m.n_ch = 8;
    m.zc_thr = 0.01f;

    float constant[EMG_WIN * EMG_MAX_CH];
    for (size_t i = 0; i < sizeof constant / sizeof constant[0]; i++) constant[i] = 0.5f;
    float feat[EMG_MAX_IN];
    emg_features(&m, constant, feat);
    CHECK(fabsf(feat[0] - 0.5f) < 1e-6f, "constant signal: MAV equals amplitude");
    CHECK(fabsf(feat[1] - 0.5f) < 1e-6f, "constant signal: RMS equals amplitude");
    CHECK(fabsf(feat[2]) < 1e-6f, "constant signal: waveform length is zero");
    CHECK(fabsf(feat[3]) < 1e-6f, "constant signal: no zero crossings");

    /* Alternating +0.5 / -0.5 on channel 0: every step crosses zero. */
    float alternating[EMG_WIN * EMG_MAX_CH];
    memset(alternating, 0, sizeof alternating);
    for (size_t i = 0; i < EMG_WIN; i++) {
        alternating[i * 8] = (i % 2 == 0) ? 0.5f : -0.5f;
    }
    emg_features(&m, alternating, feat);
    CHECK(fabsf(feat[2] - 199.0f / 200.0f) < 1e-5f, "alternating signal: waveform length");
    CHECK(fabsf(feat[3] - 199.0f / 200.0f) < 1e-5f, "alternating signal: zero crossing rate");
}

static void test_load_and_integrity(const char *model, const char *digest, const char *scratch) {
    emg_model m;
    CHECK(emg_model_load(model, digest, &m) == EMG_OK, "good model and digest load");

    /* A digest that does not match the model must be refused. */
    char bad_digest_path[512];
    snprintf(bad_digest_path, sizeof bad_digest_path, "%s/bad.sha256", scratch);
    const char *wrong = "0000000000000000000000000000000000000000000000000000000000000000  model.bin\n";
    CHECK(write_all(bad_digest_path, (const uint8_t *)wrong, strlen(wrong)), "write wrong digest");
    CHECK(emg_model_load(model, bad_digest_path, &m) == EMG_ERR_DIGEST, "wrong digest refused");

    /* One flipped byte in the model must be refused by the original digest. */
    size_t len = 0;
    uint8_t *bytes = read_all(model, &len);
    CHECK(bytes != NULL && len > 100, "read model bytes");
    if (bytes != NULL && len > 100) {
        bytes[100] ^= 0x01;
        char tampered_path[512];
        snprintf(tampered_path, sizeof tampered_path, "%s/tampered.bin", scratch);
        CHECK(write_all(tampered_path, bytes, len), "write tampered model");
        CHECK(emg_model_load(tampered_path, digest, &m) == EMG_ERR_DIGEST,
              "tampered model refused by digest");
        free(bytes);
    }

    /* Parsing a truncated or wrongly-magic buffer is a format error, not a crash. */
    size_t full_len = 0;
    uint8_t *full = read_all(model, &full_len);
    CHECK(full != NULL, "read model for parse tests");
    if (full != NULL) {
        CHECK(emg_model_parse(full, full_len - 1, &m) == EMG_ERR_FORMAT, "truncated model refused");
        uint8_t magic_bad[64];
        memcpy(magic_bad, full, sizeof magic_bad);
        magic_bad[0] = 'X';
        CHECK(emg_model_parse(magic_bad, sizeof magic_bad, &m) == EMG_ERR_FORMAT, "bad magic refused");
        CHECK(emg_model_parse(full, full_len, &m) == EMG_OK, "untouched model parses");

        /* A NaN in the standardisation mean (offset 32) must be refused. */
        uint8_t saved[4];
        memcpy(saved, full + 32, 4);
        const uint8_t nan_bits[4] = {0x00, 0x00, 0xc0, 0x7f};
        memcpy(full + 32, nan_bits, 4);
        CHECK(emg_model_parse(full, full_len, &m) == EMG_ERR_FORMAT, "NaN mean refused");
        memcpy(full + 32, saved, 4);
        free(full);
    }

    /* The digest file must hold 64 hex characters. Upper case is accepted. */
    size_t dlen = 0;
    uint8_t *dbytes = read_all(digest, &dlen);
    CHECK(dbytes != NULL && dlen >= 64, "read digest");
    if (dbytes != NULL && dlen >= 64) {
        char path[512];
        snprintf(path, sizeof path, "%s/upper.sha256", scratch);
        uint8_t upper[64];
        for (size_t i = 0; i < 64; i++) upper[i] = (uint8_t)toupper(dbytes[i]);
        CHECK(write_all(path, upper, 64), "write upper-case digest");
        CHECK(emg_model_load(model, path, &m) == EMG_OK, "upper-case digest accepted");

        snprintf(path, sizeof path, "%s/nonhex.sha256", scratch);
        uint8_t nonhex[64];
        memcpy(nonhex, dbytes, 64);
        nonhex[10] = 'g';
        CHECK(write_all(path, nonhex, 64), "write non-hex digest");
        CHECK(emg_model_load(model, path, &m) == EMG_ERR_DIGEST, "non-hex digest refused");
        free(dbytes);
    }
}

static void test_golden(const char *model, const char *digest, const char *windows_path,
                        const char *expected_path) {
    emg_model m;
    CHECK(emg_model_load(model, digest, &m) == EMG_OK, "load model for golden test");

    FILE *wf = fopen(windows_path, "r");
    FILE *ef = fopen(expected_path, "r");
    CHECK(wf != NULL && ef != NULL, "open golden files");
    if (wf == NULL || ef == NULL) {
        if (wf) fclose(wf);
        if (ef) fclose(ef);
        return;
    }

    static float window[EMG_WIN * EMG_MAX_CH];
    size_t n_values = (size_t)EMG_WIN * m.n_ch;
    size_t windows_checked = 0;
    size_t label_mismatches = 0;
    float max_logit_error = 0.0f;

    for (;;) {
        size_t read = 0;
        while (read < n_values && fscanf(wf, "%f", &window[read]) == 1) read++;
        if (read == 0) break;
        CHECK(read == n_values, "golden window is complete");
        if (read != n_values) break;

        int expected_label = 0;
        float expected_prob = 0.0f;
        if (fscanf(ef, "%d %f", &expected_label, &expected_prob) != 2) {
            CHECK(0, "golden expected line readable");
            break;
        }
        float expected_logits[EMG_MAX_OUT];
        for (uint32_t k = 0; k < m.n_out; k++) {
            if (fscanf(ef, "%f", &expected_logits[k]) != 1) {
                CHECK(0, "golden logits readable");
                break;
            }
        }

        float logits[EMG_MAX_OUT];
        int label = 0;
        float prob = 0.0f;
        emg_classify(&m, window, logits, &label, &prob);

        if (label != expected_label) label_mismatches++;
        for (uint32_t k = 0; k < m.n_out; k++) {
            float err = fabsf(logits[k] - expected_logits[k]);
            if (err > max_logit_error) max_logit_error = err;
        }
        windows_checked++;
    }

    fclose(wf);
    fclose(ef);

    CHECK(windows_checked > 0, "golden test checked at least one window");
    CHECK(label_mismatches == 0, "labels match the Python reference");
    CHECK(max_logit_error < 1e-3f, "logits match the Python reference within 1e-3");
    printf("golden: %zu windows, %zu label mismatches, max logit error %.2e\n",
           windows_checked, label_mismatches, (double)max_logit_error);
}

static void test_fail_safe(const char *model, const char *digest) {
    emg_model m;
    CHECK(emg_model_load(model, digest, &m) == EMG_OK, "load model for fail-safe test");

    static float window[EMG_WIN * EMG_MAX_CH];
    float logits[EMG_MAX_OUT];
    int label = 0;
    float prob = 1.0f;

    for (size_t i = 0; i < sizeof window / sizeof window[0]; i++) window[i] = 0.1f;
    window[3] = NAN;
    emg_classify(&m, window, logits, &label, &prob);
    CHECK(label == EMG_UNKNOWN && prob == 0.0f, "NaN sample gives unknown with probability 0");

    window[3] = INFINITY;
    label = 0;
    emg_classify(&m, window, logits, &label, &prob);
    CHECK(label == EMG_UNKNOWN && prob == 0.0f, "infinite sample gives unknown");

    window[3] = 1e30f; /* finite, but its square overflows the RMS feature */
    label = 0;
    emg_classify(&m, window, logits, &label, &prob);
    CHECK(label == EMG_UNKNOWN && prob == 0.0f, "overflowing sample gives unknown");
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s MODEL.bin MODEL.sha256 WINDOWS.txt EXPECTED.txt SCRATCH_DIR\n",
                argv[0]);
        return 1;
    }

    test_sha256();
    test_features();
    test_load_and_integrity(argv[1], argv[2], argv[5]);
    test_fail_safe(argv[1], argv[2]);
    test_golden(argv[1], argv[2], argv[3], argv[4]);

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("all C tests passed\n");
    return 0;
}
