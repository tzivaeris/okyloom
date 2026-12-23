// Lets a build made on a new distribution start on older ones (glibc 2.35 and GCC 12's libstdc++: Ubuntu 22.04, Debian 12).
// The names that newer headers ask for are defined here, inside each library, by the older functions that do the same.
#include <cstdarg>
#include <ios>

#define HERE extern "C" __attribute__((visibility("hidden")))

extern "C" {
long               old_strtol(const char *, char **, int);
long long          old_strtoll(const char *, char **, int);
unsigned long      old_strtoul(const char *, char **, int);
unsigned long long old_strtoull(const char *, char **, int);
int                old_vsscanf(const char *, const char *, va_list);
int                old_vfscanf(void *, const char *, va_list);
double             old_fmod(double, double);
}
__asm__(".symver old_strtol,strtol@GLIBC_2.2.5");
__asm__(".symver old_strtoll,strtoll@GLIBC_2.2.5");
__asm__(".symver old_strtoul,strtoul@GLIBC_2.2.5");
__asm__(".symver old_strtoull,strtoull@GLIBC_2.2.5");
__asm__(".symver old_vsscanf,__isoc99_vsscanf@GLIBC_2.7");
__asm__(".symver old_vfscanf,__isoc99_vfscanf@GLIBC_2.7");
__asm__(".symver old_fmod,fmod@GLIBC_2.2.5");

HERE long               __isoc23_strtol(const char * s, char ** e, int b)   { return old_strtol(s, e, b); }
HERE long long          __isoc23_strtoll(const char * s, char ** e, int b)  { return old_strtoll(s, e, b); }
HERE unsigned long      __isoc23_strtoul(const char * s, char ** e, int b)  { return old_strtoul(s, e, b); }
HERE unsigned long long __isoc23_strtoull(const char * s, char ** e, int b) { return old_strtoull(s, e, b); }
HERE int __isoc23_sscanf(const char * s, const char * f, ...) { va_list a; va_start(a, f); int n = old_vsscanf(s, f, a); va_end(a); return n; }
HERE int __isoc23_fscanf(void * s, const char * f, ...)       { va_list a; va_start(a, f); int n = old_vfscanf(s, f, a); va_end(a); return n; }
HERE double __wrap_fmod(double x, double y) { return old_fmod(x, y); }

// GCC 13's <iostream> leaves the start of std::cout and the others to the library; older libraries start them with this object
static std::ios_base::Init streams __attribute__((init_priority(101)));
namespace std { __attribute__((visibility("hidden"))) void ios_base_library_init() {} }
