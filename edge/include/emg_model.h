#ifndef EMG_MODEL_H
#define EMG_MODEL_H

#include <stddef.h>
#include <stdint.h>

/* Must match src/emg_edge/config.py. The model header is checked against these. */
#define EMG_WIN 200
#define EMG_MAX_CH 8
#define EMG_FEATS_PER_CH 4
#define EMG_MAX_IN (EMG_MAX_CH * EMG_FEATS_PER_CH)
#define EMG_MAX_HIDDEN 64
#define EMG_MAX_OUT 8
#define EMG_UNKNOWN (-1)

typedef enum {
    EMG_OK = 0,
    EMG_ERR_ARG = 1,
    EMG_ERR_IO = 2,
    EMG_ERR_DIGEST = 3,  /* model does not match its SHA-256 digest: refuse to run */
    EMG_ERR_FORMAT = 4   /* malformed, truncated or out-of-range model */
} emg_status;

typedef struct {
    uint32_t n_ch;
    uint32_t n_hidden;
    uint32_t n_out;
    float zc_thr;
    float conf_thr;
    float mean[EMG_MAX_IN];
    float std[EMG_MAX_IN];
    float s1;
    int8_t q1[EMG_MAX_HIDDEN][EMG_MAX_IN];
    float b1[EMG_MAX_HIDDEN];
    float s2;
    int8_t q2[EMG_MAX_OUT][EMG_MAX_HIDDEN];
    float b2[EMG_MAX_OUT];
} emg_model;

/* Parse an in-memory model. No digest check: use emg_model_load for files. */
emg_status emg_model_parse(const uint8_t *data, size_t len, emg_model *m);

/* Read model and digest files, verify SHA-256, then parse. */
emg_status emg_model_load(const char *model_path, const char *digest_path, emg_model *m);

/* window: EMG_WIN samples, each with n_ch values, sample-major.
   feat: receives n_ch * 4 values in the order [MAV, RMS, WL, ZC] per channel. */
void emg_features(const emg_model *m, const float *window, float *feat);

/* Run the network. logits (n_out values) may be NULL. label is EMG_UNKNOWN when
   the top probability is below conf_thr. prob receives the top probability.
   If the window contains NaN, infinity or values large enough to overflow a
   feature, label is EMG_UNKNOWN, prob is 0 and logits are 0. */
void emg_classify(const emg_model *m, const float *window, float *logits,
                  int *label, float *prob);

#endif
