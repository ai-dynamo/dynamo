// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fixes the hash keys of Rust std HashMap so that Dynamo's scaling decisions repeat.
// Rust std draws them with getrandom(buf, 16, GRND_INSECURE). When this library is preloaded and
// PLANNER_GYM_HASHMAP_SEED is set, that one call is answered from the seed. Every other getrandom
// call, and every call while the variable is unset, goes to the kernel unchanged.
// Build: gcc -O2 -shared -fPIC -o libfixed_hashmap_seed.so fixed_hashmap_seed.c

#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef GRND_INSECURE
#define GRND_INSECURE 0x0004
#endif

static uint64_t
splitmix64(uint64_t* s)
{
  uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

ssize_t
getrandom(void* buf, size_t buflen, unsigned int flags)
{
  const char* seed = getenv("PLANNER_GYM_HASHMAP_SEED");
  if (seed != NULL && *seed != '\0') {
    if ((flags & GRND_INSECURE) && buflen == 16) {
      uint64_t s = strtoull(seed, NULL, 0);
      unsigned char* p = (unsigned char*)buf;
      size_t i = 0;
      while (i < buflen) {
        uint64_t v = splitmix64(&s);
        size_t n = buflen - i < 8 ? buflen - i : 8;
        memcpy(p + i, &v, n);
        i += n;
      }
      return (ssize_t)buflen;
    }
  }
  return syscall(SYS_getrandom, buf, buflen, flags);
}
