/* ganit_rt.c - the runtime library linked into native Ganit programs.
 *
 * Printing and errors follow the interpreter exactly (interpreter/ganit.py), so a
 * native program prints what `ganitc run` and the interpreter print. The code
 * generators (compiler/src/x86.rs, arm64.rs) call these functions; everything else is plain
 * machine code. Kept in C with no libraries beyond libc and libm, so it builds
 * anywhere a C compiler does.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const char *gn_src_lines[]; /* the program's source, for error messages */
extern long gn_src_count;
extern void gn_f0(void);           /* the program's top level */

long gn_call_line;                 /* line of the call being made, for "ended without a result" */

/* A module whose top level is running: mistakes name its file and show its lines. */
struct gn_file { const char *name; const char **lines; long count; };
const struct gn_file *gn_cur_file;
long gn_depth;                     /* how deep the calls are */

void gn_print_i64(long v) { printf("%ld", v); }
void gn_print_bool(long b) { fputs(b ? "true" : "false", stdout); }
void gn_print_text(const char *s) { fputs(s, stdout); }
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

static void source_line(long line) {
    const char **lines = gn_cur_file ? gn_cur_file->lines : gn_src_lines;
    long count = gn_cur_file ? gn_cur_file->count : gn_src_count;
    if (line < 1 || line > count) return;
    const char *s = lines[line - 1];
    while (*s == ' ' || *s == '\t' || *s == '\r') s++;
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r')) n--;
    fprintf(stderr, "    %ld | %.*s\n", line, (int)n, s);
}

/* A run-time mistake: the interpreter's message, the line, and a hint. */
void gn_fail(long line, const char *msg, const char *hint) {
    fflush(stdout);
    if (line > 0 && gn_cur_file) {
        fprintf(stderr, "Error in %s on line %ld: %s\n", gn_cur_file->name, line, msg);
        source_line(line);
    } else if (line > 0) {
        fprintf(stderr, "Error on line %ld: %s\n", line, msg);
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
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

int main(void) {
    gn_f0();
    fflush(stdout);
    return 0;
}
