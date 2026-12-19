#include "emg_model.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "emg_sha256.h"

#define HEADER_SIZE 32u
#define MAX_FILE_BYTES (1u << 20)

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float rd_f32(const uint8_t *p) {
    uint32_t bits = rd_u32(p);
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static int8_t rd_i8(const uint8_t *p) {
    int v = p[0];
    return (int8_t)(v > 127 ? v - 256 : v);
}

static int is_positive_finite(float f) {
    return isfinite(f) && f > 0.0f;
}

emg_status emg_model_parse(const uint8_t *data, size_t len, emg_model *m) {
    if (data == NULL || m == NULL) {
        return EMG_ERR_ARG;
    }
    if (len < HEADER_SIZE || memcmp(data, "EMG1", 4) != 0) {
        return EMG_ERR_FORMAT;
    }

    uint32_t version = rd_u32(data + 4);
    uint32_t n_ch = rd_u32(data + 8);
    uint32_t win = rd_u32(data + 12);
    uint32_t n_hidden = rd_u32(data + 16);
    uint32_t n_out = rd_u32(data + 20);
    float zc_thr = rd_f32(data + 24);
    float conf_thr = rd_f32(data + 28);

    if (version != 1 || win != EMG_WIN) return EMG_ERR_FORMAT;
    if (n_ch < 1 || n_ch > EMG_MAX_CH) return EMG_ERR_FORMAT;
    if (n_hidden < 1 || n_hidden > EMG_MAX_HIDDEN) return EMG_ERR_FORMAT;
    if (n_out < 2 || n_out > EMG_MAX_OUT) return EMG_ERR_FORMAT;
    if (!isfinite(zc_thr) || zc_thr < 0.0f) return EMG_ERR_FORMAT;
    if (!isfinite(conf_thr) || conf_thr < 0.0f || conf_thr > 1.0f) return EMG_ERR_FORMAT;

    size_t n_in = (size_t)n_ch * EMG_FEATS_PER_CH;
    size_t expected = HEADER_SIZE
        + 4 * n_in            /* mean */
        + 4 * n_in            /* std */
        + 4                   /* s1 */
        + n_hidden * n_in     /* q1 */
        + 4 * n_hidden        /* b1 */
        + 4                   /* s2 */
        + n_out * n_hidden    /* q2 */
        + 4 * n_out;          /* b2 */
    if (len != expected) return EMG_ERR_FORMAT;

    memset(m, 0, sizeof *m);
    m->n_ch = n_ch;
    m->n_hidden = n_hidden;
    m->n_out = n_out;
    m->zc_thr = zc_thr;
    m->conf_thr = conf_thr;

    const uint8_t *p = data + HEADER_SIZE;
    for (size_t i = 0; i < n_in; i++, p += 4) {
        m->mean[i] = rd_f32(p);
        if (!isfinite(m->mean[i])) return EMG_ERR_FORMAT;
    }
    for (size_t i = 0; i < n_in; i++, p += 4) {
        m->std[i] = rd_f32(p);
        if (!is_positive_finite(m->std[i])) return EMG_ERR_FORMAT;
    }

    m->s1 = rd_f32(p);
    p += 4;
    if (!is_positive_finite(m->s1)) return EMG_ERR_FORMAT;
    for (uint32_t j = 0; j < n_hidden; j++) {
        for (size_t i = 0; i < n_in; i++, p++) m->q1[j][i] = rd_i8(p);
    }
    for (uint32_t j = 0; j < n_hidden; j++, p += 4) {
        m->b1[j] = rd_f32(p);
        if (!isfinite(m->b1[j])) return EMG_ERR_FORMAT;
    }

    m->s2 = rd_f32(p);
    p += 4;
    if (!is_positive_finite(m->s2)) return EMG_ERR_FORMAT;
    for (uint32_t k = 0; k < n_out; k++) {
        for (uint32_t j = 0; j < n_hidden; j++, p++) m->q2[k][j] = rd_i8(p);
    }
    for (uint32_t k = 0; k < n_out; k++, p += 4) {
        m->b2[k] = rd_f32(p);
        if (!isfinite(m->b2[k])) return EMG_ERR_FORMAT;
    }

    return EMG_OK;
}

static emg_status read_file(const char *path, uint8_t **out, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return EMG_ERR_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return EMG_ERR_IO; }
    long size = ftell(f);
    if (size < 0 || (unsigned long)size > MAX_FILE_BYTES) { fclose(f); return EMG_ERR_IO; }
    rewind(f);

    uint8_t *buf = malloc(size > 0 ? (size_t)size : 1);
    if (buf == NULL) { fclose(f); return EMG_ERR_IO; }
    size_t got = fread(buf, 1, (size_t)size, f);
    fclose(f);
    if (got != (size_t)size) { free(buf); return EMG_ERR_IO; }

    *out = buf;
    *out_len = got;
    return EMG_OK;
}

emg_status emg_model_load(const char *model_path, const char *digest_path, emg_model *m) {
    if (model_path == NULL || digest_path == NULL || m == NULL) return EMG_ERR_ARG;

    uint8_t *data = NULL;
    size_t len = 0;
    emg_status st = read_file(model_path, &data, &len);
    if (st != EMG_OK) return st;

    uint8_t *digest_bytes = NULL;
    size_t digest_len = 0;
    st = read_file(digest_path, &digest_bytes, &digest_len);
    if (st != EMG_OK) {
        free(data);
        return st;
    }

    /* Expected form: "<64 hex chars>  model.bin". Only the hex part is compared. */
    int digest_ok = digest_len >= 64 && (digest_len == 64 || isspace(digest_bytes[64]));
    for (size_t i = 0; i < 64 && digest_ok; i++) {
        if (!isxdigit(digest_bytes[i])) digest_ok = 0;
    }
    if (digest_ok) {
        char actual[65];
        emg_sha256_hex(data, len, actual);
        /* Compare every character so the time taken does not depend on where
           the first difference is. */
        unsigned diff = 0;
        for (size_t i = 0; i < 64; i++) {
            diff |= (unsigned)(actual[i] ^ (char)tolower(digest_bytes[i]));
        }
        digest_ok = (diff == 0);
    }
    free(digest_bytes);
    if (!digest_ok) {
        free(data);
        return EMG_ERR_DIGEST;
    }

    st = emg_model_parse(data, len, m);
    free(data);
    return st;
}

void emg_features(const emg_model *m, const float *window, float *feat) {
    const uint32_t nch = m->n_ch;
    for (uint32_t c = 0; c < nch; c++) {
        float sum_abs = 0.0f;
        float sum_sq = 0.0f;
        float wl = 0.0f;
        uint32_t zc = 0;

        for (uint32_t i = 0; i < EMG_WIN; i++) {
            float x = window[i * nch + c];
            sum_abs += fabsf(x);
            sum_sq += x * x;
            if (i + 1 < EMG_WIN) {
                float y = window[(i + 1) * nch + c];
                float d = y - x;
                wl += fabsf(d);
                if (x * y < 0.0f && fabsf(d) >= m->zc_thr) zc++;
            }
        }

        feat[c * EMG_FEATS_PER_CH + 0] = sum_abs / EMG_WIN;
        feat[c * EMG_FEATS_PER_CH + 1] = sqrtf(sum_sq / EMG_WIN);
        feat[c * EMG_FEATS_PER_CH + 2] = wl / EMG_WIN;
        feat[c * EMG_FEATS_PER_CH + 3] = (float)zc / EMG_WIN;
    }
}

void emg_classify(const emg_model *m, const float *window, float *logits,
                  int *label, float *prob) {
    const size_t n_in = (size_t)m->n_ch * EMG_FEATS_PER_CH;

    /* Fail safe: if the window holds NaN or infinity, or a value so large that
       a feature overflows, do not guess. ReLU would turn NaN into 0 and the
       network would then answer from its biases alone. */
    *label = EMG_UNKNOWN;
    *prob = 0.0f;
    if (logits != NULL) {
        for (uint32_t k = 0; k < m->n_out; k++) logits[k] = 0.0f;
    }

    float feat[EMG_MAX_IN];
    emg_features(m, window, feat);

    float x[EMG_MAX_IN];
    for (size_t i = 0; i < n_in; i++) {
        x[i] = (feat[i] - m->mean[i]) / m->std[i];
        if (!isfinite(x[i])) return;
    }

    float h[EMG_MAX_HIDDEN];
    for (uint32_t j = 0; j < m->n_hidden; j++) {
        float acc = 0.0f;
        for (size_t i = 0; i < n_in; i++) {
            acc += ((float)m->q1[j][i] * m->s1) * x[i];
        }
        acc += m->b1[j];
        h[j] = acc > 0.0f ? acc : 0.0f;
    }

    float out[EMG_MAX_OUT];
    for (uint32_t k = 0; k < m->n_out; k++) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < m->n_hidden; j++) {
            acc += ((float)m->q2[k][j] * m->s2) * h[j];
        }
        out[k] = acc + m->b2[k];
        if (!isfinite(out[k])) return;
    }
    if (logits != NULL) {
        for (uint32_t k = 0; k < m->n_out; k++) logits[k] = out[k];
    }

    float max_logit = out[0];
    for (uint32_t k = 1; k < m->n_out; k++) {
        if (out[k] > max_logit) max_logit = out[k];
    }
    float sum = 0.0f;
    float probs[EMG_MAX_OUT];
    for (uint32_t k = 0; k < m->n_out; k++) {
        probs[k] = expf(out[k] - max_logit);
        sum += probs[k];
    }

    uint32_t best = 0;
    for (uint32_t k = 0; k < m->n_out; k++) {
        probs[k] /= sum;
        if (probs[k] > probs[best]) best = k;
    }

    *prob = probs[best];
    *label = (probs[best] < m->conf_thr) ? EMG_UNKNOWN : (int)best;
}
