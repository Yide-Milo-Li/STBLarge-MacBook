#pragma once

// Makes one allocation of the calling thread fail. This replaces the program's operator new, so
// include it from one source file of a test program only.

#include <stddef.h>
#include <stdint.h>

#include <cstdlib>
#include <new>

// Allocations this thread may still make before one fails; below 0: none does. The failure disarms
// it, so the code that cleans up can allocate again. Other threads never see it.
static thread_local int64_t allocations_left = -1;

// Not inlined: GCC would see malloc() beside operator delete and warn of a mismatched pair.
__attribute__((noinline)) void *operator new(size_t bytes) {
    if (allocations_left >= 0 && allocations_left-- == 0) throw std::bad_alloc();
    if (void *p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
__attribute__((noinline)) void operator delete(void *p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void *p, size_t) noexcept { std::free(p); }
