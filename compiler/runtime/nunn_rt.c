/* nunn_rt.c - the runtime library linked into native Nunn programs.
 *
 * Printing and errors follow the interpreter exactly (interpreter/nunn.py), so a
 * native program prints what `nunnc run` and the interpreter print. The code
 * generators (compiler/src/x86.rs, arm64.rs, i386.rs, armv7.rs) call these functions; everything else is plain
 * machine code. Whole numbers are 64-bit (long long) on every machine, 32-bit ones
 * included, to match the generated code and capi.rs. Kept in C with no libraries beyond libc and libm, so it builds
 * anywhere a C compiler does.
 */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const char *gn_src_lines[]; /* the program's source, for error messages */
extern long long gn_src_count;
extern void gn_f0(void);           /* the program's top level */

long long gn_call_line;                /* line of the call being made, for "ended without a result" */

/* A module whose top level is running: mistakes name its file and show its lines. */
struct gn_file { const char *name; const char **lines; long long count; };
const struct gn_file *gn_cur_file;
/* Line n of the module with number m is m * GN_MODULE_LINES + n (compiler/src/error.rs). */
#define GN_MODULE_LINES 1048576
static const struct gn_file **gn_files;
static long long gn_n_files;
long long gn_depth;                    /* how deep the calls are */

void gn_print_i64(long long v) { printf("%lld", v); }
void gn_print_bool(long long b) { fputs(b ? "true" : "false", stdout); }
void gn_print_text(const char *s) { fputs(s, stdout); }
void gn_print_bytes(const char *s, long long n) { fwrite(s, 1, (size_t)n, stdout); }
void gn_print_none(void) { fputs("none", stdout); }
void gn_print_space(void) { putchar(' '); }
void gn_print_end(void) { putchar('\n'); }

/* show(): whole floats print without a decimal point, others like Python's .10g */
void gn_print_f64(double v) {
    if (isinf(v)) { fputs(v > 0 ? "inf" : "-inf", stdout); return; }
    if (isnan(v)) { fputs("nan", stdout); return; }
    if (v == floor(v) && fabs(v) < 1e15) { printf("%lld", (long long)v); return; }
    printf("%.10g", v);
}

static void source_line(long long line) {
    const char **lines = gn_cur_file ? gn_cur_file->lines : gn_src_lines;
    long long count = gn_cur_file ? gn_cur_file->count : gn_src_count;
    if (line < 1 || line > count) return;
    const char *s = lines[line - 1];
    while (*s == ' ' || *s == '\t' || *s == '\r') s++;
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r')) n--;
    fprintf(stderr, "    %lld | %.*s\n", line, (int)n, s);
}

/* A module starts: its number stands for the file that is running now. */
void gn_module_file(long long number) {
    if (number >= gn_n_files) {
        gn_files = realloc(gn_files, (size_t)(number + 1) * sizeof *gn_files);
        if (!gn_files) abort();
        while (gn_n_files <= number) gn_files[gn_n_files++] = NULL;
    }
    gn_files[number] = gn_cur_file;
}

/* A run-time mistake: the interpreter's message, the line, and a hint. */
void gn_fail(long long line, const char *msg, const char *hint) {
    fflush(stdout);
    if (line > 0) {
        long long m = line / GN_MODULE_LINES;
        gn_cur_file = m > 0 && m < gn_n_files ? gn_files[m] : NULL;
        line %= GN_MODULE_LINES;
    }
    if (line > 0 && gn_cur_file) {
        fprintf(stderr, "Error in %s on line %lld: %s\n", gn_cur_file->name, line, msg);
        source_line(line);
    } else if (line > 0) {
        fprintf(stderr, "Error on line %lld: %s\n", line, msg);
        source_line(line);
    } else {
        fprintf(stderr, "Error: %s\n", msg);
    }
    if (hint && *hint) fprintf(stderr, "  Hint: %s\n", hint);
    exit(1);
}

/* Python's % on floats: the result takes the sign of the divisor. */
double gn_fmod(double a, double b) {
    double r = fmod(a, b);
    if (r == 0) return copysign(0.0, b);
    if ((r < 0) != (b < 0)) r += b;
    return r;
}

/* 64-bit whole-number maths for 32-bit machines (compiler/src/i386.rs), with the same
 * errors as the machine instructions give on 64-bit machines. */
static const char *too_big = "this whole number is too big for 64 bits";
static const char *too_big_hint = "compiled programs use 64-bit whole numbers; use a decimal (1.0) for larger values";

static void nonzero(long long b, long long line) {
    if (b == 0) gn_fail(line, "division by zero", "check the divisor is not 0 before dividing");
}

/* A whole decimal as a whole number (floor and ceil): one past 64 bits is a mistake. */
static long long whole(double v, const char *name, long long line) {
    if (!isfinite(v)) {
        char msg[80];
        snprintf(msg, sizeof msg, "%s(): %s cannot become a whole number",
                 name, isnan(v) ? "not-a-number" : "infinity");
        gn_fail(line, msg, "");
    }
    if (!(v >= -9223372036854775808.0 && v < 9223372036854775808.0)) gn_fail(line, too_big, too_big_hint);
    return (long long)v;
}
long long gn_floor(double v, long long line) { return whole(floor(v), "floor", line); }
long long gn_ceil(double v, long long line) { return whole(ceil(v), "ceil", line); }

/* a ^ b on decimals: what is not a real number is a mistake, as sqrt(-1) is
 * (compiler/src/runtime.rs, power). */
double gn_pow(double a, double b, long long line) {
    if (a == 0 && b < 0) nonzero(0, line);
    double r = pow(a, b);
    if (isnan(r) && !isnan(a) && !isnan(b))
        gn_fail(line, "a negative number can only be raised to whole-number powers",
                "the result would not be a real number");
    return r;
}

long long gn_mul64(long long a, long long b, long long line) {
    long long r;
    if (__builtin_mul_overflow(a, b, &r)) gn_fail(line, too_big, too_big_hint);
    return r;
}

/* Python's %: the remainder takes the divisor's sign */
long long gn_mod64(long long a, long long b, long long line) {
    nonzero(b, line);
    if (b == -1) return 0;
    long long r = a % b;
    if (r != 0 && ((r ^ b) < 0)) r += b;
    return r;
}

/* a / b rounded toward zero, and the remainder */
long long gn_div64(long long a, long long b, long long line, long long *rem) {
    nonzero(b, line);
    if (b == -1) {
        if (a == LLONG_MIN) gn_fail(line, too_big, too_big_hint);
        *rem = 0;
        return -a;
    }
    *rem = a % b;
    return a / b;
}

/* Conversions for machines without one instruction for them (compiler/src/armv7.rs). */
double gn_i64_to_f64(long long v) { return (double)v; }

void gn_set_args(long long argc, char **argv);

int main(int argc, char **argv) {
    /* each line goes out when it is printed, even into a pipe or a log (a long-running
       service such as aios-ai shows its lines in the system log as they happen) */
    setvbuf(stdout, NULL, _IOLBF, 0);
    gn_set_args(argc, argv);
    gn_f0();
    if (fflush(stdout) || ferror(stdout)) {     /* a full disk: never as if all went well */
        if (errno == EPIPE) return 141;         /* nobody reads any more, and SIGPIPE is ignored: as put_out() */
        fputs("Error: the output could not be written\n  Hint: is the disk full?\n", stderr);
        return 1;
    }
    return 0;
}
