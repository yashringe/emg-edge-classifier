#ifndef EMG_SHA256_H
#define EMG_SHA256_H

#include <stddef.h>
#include <stdint.h>

/* One-shot SHA-256 (FIPS 180-4). out must hold 32 bytes. */
void emg_sha256(const uint8_t *data, size_t len, uint8_t out[32]);

/* Lower-case hex digest. out must hold 65 bytes (64 hex characters + NUL). */
void emg_sha256_hex(const uint8_t *data, size_t len, char out[65]);

#endif
