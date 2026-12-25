/* Where a program's time goes, by function, when the machine has no perf: every
   few milliseconds of processor time the address being run is noted, and at the end they are
   counted by symbol (the program must not be stripped; nunnc's are not).

       cc -O2 -shared -fPIC -o samples.so tests/bench/samples.c
       LD_PRELOAD=$PWD/samples.so ./program ... 2> addresses
       python3 tests/bench/samples.py ./program addresses                        */
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <ucontext.h>

#define MOST 1000000
static unsigned long at[MOST];
static int n;

static void tick(int s, siginfo_t *i, void *c) {
    (void)s; (void)i;
    int k = __sync_fetch_and_add(&n, 1);
    if (k < MOST) at[k] = ((ucontext_t *)c)->uc_mcontext.gregs[REG_RIP];
}

__attribute__((constructor)) static void start(void) {
    struct sigaction a = {0};
    a.sa_sigaction = tick;
    a.sa_flags = SA_SIGINFO | SA_RESTART;
    sigaction(SIGPROF, &a, 0);
    struct itimerval t = {{0, 1000}, {0, 1000}};
    setitimer(ITIMER_PROF, &t, 0);
}

__attribute__((destructor)) static void stop(void) {
    struct itimerval off = {{0, 0}, {0, 0}};
    setitimer(ITIMER_PROF, &off, 0);
    FILE *m = fopen("/proc/self/maps", "r");
    char line[600];
    while (m && fgets(line, sizeof line, m)) fprintf(stderr, "map %s", line);
    for (int k = 0; k < n && k < MOST; k++) fprintf(stderr, "at %lx\n", at[k]);
}
