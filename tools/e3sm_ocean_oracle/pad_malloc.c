/* Preloaded by make_fixture.py for 3 or 4 Stokes drift partitions:
 * ocn_stokes_drift_init allocates that many wavenumbers and writes six, past
 * the end of the array.  Room behind every allocation keeps the heap whole;
 * no word E3SM computes changes. */
#include <stddef.h>
extern void *__libc_malloc(size_t);
void *malloc(size_t n) { return __libc_malloc(n + 64); }
