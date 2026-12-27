#!/usr/bin/env python3
"""Nunn's own library (lib/, decision 270): the interpreter, `nunnc run` and `nunnc build`
must give what Python's own modules give on random inputs, stop at mistakes with the right
words, find lib/ from any folder, and print what docs/library.md says; every function there
has an example.

    python3 tests/check_library.py [module ...]     # e.g. dates; all of them without one
    SEED=7 CASES=3000 python3 tests/check_library.py
"""
import calendar, collections, csv, datetime as dt, hashlib, io, json, math, os, pathlib, random, re, shutil, statistics, struct, subprocess, sys, tempfile, textwrap, unicodedata
from fractions import Fraction
from zoneinfo import ZoneInfo

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIB = ROOT / "lib"
NUNN = [sys.executable, str(ROOT / "interpreter" / "nunn.py")]
NUNNC = str(ROOT / "compiler" / "target" / "release" / "nunnc")
CASES = int(os.environ.get("CASES", "600"))
RNG = random.Random(int(os.environ.get("SEED", "270")))
BAD = 0


def wrong(what):
    global BAD
    BAD += 1
    if BAD <= 12:
        print("WRONG:", what[:600])


def run(cmd, cwd=None):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=cwd, encoding="utf-8")
    return r.stdout + r.stderr


def ways(folder, prog):
    """(who, output) of the program in every way of running it."""
    yield "interpreter", run(NUNN + [str(prog)])
    yield "nunnc run", run([NUNNC, "run", str(prog)])
    made = folder / "made"
    built = run([NUNNC, "build", str(prog), "-o", str(made)])
    yield "nunnc build", run([str(made)]) if made.exists() else built
    made.unlink(missing_ok=True)


def compare(folder, name, program, cases, same=lambda got, want: got == want):
    """cases: (input, what the program should print for it), one line each."""
    (folder / "cases.json").write_text(json.dumps([c for c, _ in cases]), encoding="utf-8")
    prog = folder / f"{name}.nn"
    prog.write_text(program, encoding="utf-8")
    for who, out in ways(folder, prog):
        got = out.split("\n")[:-1]
        if len(got) != len(cases):
            wrong(f"{name} ({who}): {len(got)} lines for {len(cases)} cases; it ends:\n" + "\n".join(got[-4:]))
            continue
        for (case, want), line in zip(cases, got):
            if not same(line, want):
                wrong(f"{name} ({who}): {case!r}\n    gives {line}\n    not   {want}")


def mistakes(folder, name, pairs):
    """Each line of code stops with these words in its message."""
    prog = folder / "wrong.nn"
    for code, words in pairs:
        prog.write_text(f"import {name}\nprint({code})\n", encoding="utf-8")
        for who, cmd in (("interpreter", NUNN), ("nunnc run", [NUNNC, "run"])):
            out = run(cmd + [str(prog)])
            if not out.startswith("Error") or words not in out:
                wrong(f"{who}: {code} should stop with \"{words}\", not:\n{out}")


# ------------------------------------------------------------ dates
DATES = """import dates
for c in from_json(read("cases.json")) {
    if c[0] == "date" {
        let d = dates.date(c[1], c[2], c[3])
        print(dates.written(d), dates.is_leap(c[1]), dates.days_in_month(c[1], c[2]), dates.day_of_year(d), dates.day_number(d),
              dates.weekday(d), dates.weekday_number(d), dates.week(d), dates.format(d, "{Day} {d} {Mon} {year}|{day}/{month}|{Month}"),
              dates.from_day_number(dates.day_number(d)) == d, dates.read_date(dates.written(d)) == d)
    } else if c[0] == "sum" {
        let d = dates.read_date(c[1])
        print(dates.written(dates.add_days(d, c[2])), dates.written(dates.add_months(d, c[3])), dates.days_between(d, dates.read_date(c[4])))
    } else if c[0] == "read" {
        print(dates.written(dates.read_date_as(c[1], c[2])))
    } else if c[0] == "unix" {
        let m = dates.from_unix(c[1], c[2])
        print(dates.written(m), dates.to_unix(m) == c[1], dates.format(m, "{h} {am}"), dates.read_moment(dates.written(m)) == dates.in_zone(m, dates.format(m, "{offset}")),
              dates.written(dates.later(m, c[3] * 1 min)), dates.between(m, dates.later(m, c[3] * 1 s)) == c[3] * 1 s)
    } else {
        let m = dates.moment(dates.date(c[1], c[2], c[3]), c[4], c[5], c[6], "India")
        print(dates.to_unix(m), dates.format(m, "{offset}"))
    }
}
"""
INDIA = ZoneInfo("Asia/Kolkata")


def yes(b): return "true" if b else "false"


def months_later(d, n):
    y, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    return d.replace(year=y, month=m + 1, day=min(d.day, calendar.monthrange(y, m + 1)[1]))


def zoned(unix, zone):
    return (dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=unix)).astimezone(zone)


def dates(folder):
    def a_date():
        if RNG.random() < 0.3:   # around the ends of months and years, and leap days
            y = RNG.choice([1, 4, 100, 400, 1600, 1900, 1999, 2000, 2023, 2024, 2026, 2100, 2400, 9999])
            m = RNG.choice([1, 2, 3, 12])
            return dt.date(y, m, RNG.choice([1, 2, 28, calendar.monthrange(y, m)[1]]))
        return dt.date.fromordinal(RNG.randint(1, dt.date.max.toordinal()))
    cases = []
    for _ in range(CASES):
        d = a_date()
        iso = d.isocalendar()
        n = d.toordinal() - 719163
        weekish = f"[{iso[0]}, {iso[1]}]"
        if iso[0] > 9999 or d.toordinal() + 4 - iso[2] > dt.date.max.toordinal() or iso[0] < 1:
            continue             # the week's Thursday is outside the calendar
        months = calendar.month_name[d.month]
        cases.append((["date", d.year, d.month, d.day],
                      f"{d.isoformat()} {yes(calendar.isleap(d.year))} {calendar.monthrange(d.year, d.month)[1]} "
                      f"{d.timetuple().tm_yday} {n} {calendar.day_name[d.weekday()]} {iso[2]} {weekish} "
                      f"{calendar.day_abbr[d.weekday()]} {d.day} {months[:3]} {d.year:04}|{d.day:02}/{d.month:02}|{months} true true"))
        days = RNG.randint(1, dt.date.max.toordinal()) - d.toordinal() if RNG.random() < 0.3 else RNG.randint(-400, 400)
        days = max(1 - d.toordinal(), min(dt.date.max.toordinal() - d.toordinal(), days))
        months_on = max(12 - d.year * 12 - d.month + 1, min(9999 * 12 + 11 - d.year * 12 - d.month + 1, RNG.randint(-40, 40)))
        other = a_date()
        cases.append((["sum", d.isoformat(), days, months_on, other.isoformat()],
                      f"{d + dt.timedelta(days)} {months_later(d, months_on)} {(other - d).days}"))
        order = RNG.choice(["dmy", "mdy", "ymd"])
        short = RNG.choice([str(d.month), f"{d.month:02}", months, months[:3], months[:3].upper()])
        parts = {"d": RNG.choice([str(d.day), f"{d.day:02}"]), "m": short, "y": f"{d.year:04}"}
        cases.append((["read", RNG.choice(["/", "-", ".", " ", ", "]).join(parts[c] for c in order), order], d.isoformat()))
        zone = RNG.choice(["India", "UTC", "+05:30", "-03:30", "+14:00", "-12:00"])
        tz = {"India": INDIA, "UTC": dt.timezone.utc}.get(zone) or dt.timezone(
            (-1 if zone[0] == "-" else 1) * dt.timedelta(hours=int(zone[1:3]), minutes=int(zone[4:])))
        unix = RNG.choice([RNG.randint(-2 * 10**9, 5 * 10**9), RNG.choice([-891581400, -872058600, -862637400, -764145000]) + RNG.randint(-9000, 9000)])
        m, on = zoned(unix, tz), RNG.randint(-5000, 5000)
        cases.append((["unix", unix, zone, on], f"{m.isoformat()} true {m.hour % 12 or 12} {'am' if m.hour < 12 else 'pm'} true "
                      f"{zoned(unix + 60 * on, tz).isoformat()} true"))
        local = m.astimezone(INDIA).replace(tzinfo=INDIA, fold=0)
        cases.append((["local", local.year, local.month, local.day, local.hour, local.minute, local.second],
                      f"{int((local - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)).total_seconds())} {local.isoformat()[-6:]}"))
    compare(folder, "dates_cases", DATES, cases)
    (folder / "now.nn").write_text('import dates\nprint(dates.unix_now(), dates.written(dates.today("India")), dates.written(dates.now("India")))\n')
    for who, out in ways(folder, folder / "now.nn"):
        at = dt.datetime.now(INDIA)
        said = out.split()
        if len(said) != 3 or abs(at.timestamp() - int(said[0])) > 5 or not said[2].startswith(said[1]):
            wrong(f"dates.unix_now() ({who}) at {at}: {out}")
    mistakes(folder, "dates", [
        ("dates.date(2026, 2, 29)", "February 2026 has no day 29; it has 28 days"),
        ("dates.date(2026, 13, 1)", "there is no month 13; months go from 1 to 12"),
        ("dates.date(0, 1, 1)", "the year 0 is outside the calendar's 1 to 9999"),
        ("dates.add_days(dates.date(9999, 12, 31), 1)", "outside the calendar's years 1 to 9999"),
        ('dates.read_date("25/12/2026")', "is not a date written as 2026-12-25"),
        ('dates.read_date("")', "is not a date written as 2026-12-25"),
        ('dates.read_date_as("25/12/26", "dmy")', "is not a date in the order dmy, its year with four digits"),
        ('dates.read_date_as("25/12/2026", "dd")', "the order 'dd' is not"),
        ('dates.now("Mars")', "the zone 'Mars' is not known"),
        ('dates.moment(dates.date(2026, 1, 1), 24, 0, 0, "UTC")', "there is no hour 24; hours go from 0 to 23"),
        ('dates.moment(dates.date(1900, 1, 1), 0, 0, 0, "India")', "India had no single time before 1906"),
        ('dates.read_moment("2026-12-25")', "is not a moment written as"),
        ('dates.format(dates.date(2026, 1, 1), "{hour}")', "a date has no {hour}; a moment has"),
        ('dates.format(dates.date(2026, 1, 1), "{yaer}")', "a date's pattern has no {yaer}"),
        ('dates.format(dates.date(2026, 1, 1), "{year")', "has a { without its }"),
    ])


# ------------------------------------------------------------ CSV
CSV = r"""import csv
import exact
fn one_line(t) { return replace(replace(text(t), "\n", "⏎"), "\r", "␍") }
for c in from_json(read("cases.json")) {
    if c[0] == "rows" { print(one_line(csv.rows_with(c[1], c[2]))) }
    else if c[0] == "write" { print(one_line(csv.from_rows_with(c[1], c[2]))) }
    else if c[0] == "table" {
        let t = csv.table(c[1])
        print(one_line(t), one_line(csv.from_table(t)))
    } else if c[0] == "file" {
        csv.save("saved.csv", csv.load(c[1]))
        print(one_line(csv.load(c[1])), csv.load("saved.csv") == csv.load(c[1]))
    } else if c[0] == "number" { print(csv.is_number(c[1])) }
    else { print(exact.digits(c[1])) }
}
"""


def shown(v):
    """A list or map of text as Nunn prints it, on one line."""
    if isinstance(v, list): return "[" + ", ".join(map(shown, v)) + "]"
    if isinstance(v, dict): return "{" + ", ".join(f"{shown(k)}: {shown(x)}" for k, x in v.items()) + "}"
    return '"' + one_line(v).replace('"', '\\"') + '"' if isinstance(v, str) else str(v)


def one_line(t): return t.replace("\n", "⏎").replace("\r", "␍")


def python_rows(t, sep=","):
    return [r for r in csv.reader(io.StringIO(t, newline=""), delimiter=sep) if r]


def python_text(rows, sep=",", **how):
    out = io.StringIO(newline="")
    csv.writer(out, delimiter=sep, **how).writerows(rows)
    return out.getvalue()


def is_float(t):
    return bool(re.fullmatch(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?", t))


def csv_files(folder):
    def cell(): return "".join(RNG.choice(["a", "B", "7", " ", ",", ";", '"', '""', "\n", "\r\n", "\t", "தமிழ்", "हि", "👩‍🌾", "é"])
                               for _ in range(RNG.choice([0, 1, 1, 2, 3, 6])))
    cases, seps = [], [",", ";", "\t", "|"]
    for i in range(CASES):
        sep, wide = RNG.choice(seps), RNG.randint(1, 4)
        data = [[cell() for _ in range(wide)] for _ in range(RNG.randint(1, 5))]
        written = python_text(data, sep, quoting=RNG.choice([csv.QUOTE_ALL, csv.QUOTE_MINIMAL]), lineterminator=RNG.choice(["\n", "\r\n"]))
        cases.append((["rows", written, sep], shown(data)))
        # any text at all, where Python finds every quote closed
        junk = "".join(RNG.choice(["a", "b c", ",", ",", '"', '"', '""', "\n", "\r\n", "\r", " "]) for _ in range(RNG.randint(0, 14)))
        if python_rows(junk + "\nZZ\n")[-1] == ["ZZ"]:
            cases.append((["rows", junk, ","], shown(python_rows(junk))))
        cases.append((["write", data, sep], ("write", data, sep)))
        names = [f"n{k} {cell()}" for k in range(wide)]
        entries = [dict(zip(names, row)) for row in data]
        t = python_text([names] + data)
        cases.append((["table", t], ("table", [names] + data, shown(entries) + " ")))
        if i % 10 == 0:
            (folder / f"file{i}.csv").write_bytes(RNG.choice([b"", b"\xef\xbb\xbf"]) + t.encode())
            # read() makes every end of line in a text file "\n"
            cases.append((["file", f"file{i}.csv"], (shown(entries) + " true").replace("␍⏎", "⏎").replace("␍", "⏎")))
        t = "".join(RNG.choice("0123456789.+-eE x") for _ in range(RNG.randint(0, 5)))
        cases.append((["number", t], yes(is_float(t))))
        x = RNG.choice([RNG.random(), RNG.uniform(-1e6, 1e6), round(RNG.uniform(0, 1e5), 2), struct.unpack("d", RNG.randbytes(8))[0],
                        RNG.randint(-10**15, 10**15) / 7, 5e-324, 1.7976931348623157e308, 0.1 + 0.2, 1e15, 1e16, 1e22, 1e23, -0.0001])
        if math.isfinite(x):
            cases.append((["exact", x], ("exact", x)))

    def same(got, want):
        if isinstance(want, str):
            return got == want
        back = got.replace("⏎", "\n").replace("␍", "\r")
        if want[0] == "write":
            return python_rows(back, want[2]) == want[1]
        if want[0] == "table":
            return back.startswith(want[2].replace("⏎", "\n").replace("␍", "\r")) and python_rows(back[len(want[2].replace("⏎", "\n")):]) == want[1]
        digits = [re.sub("[^0-9]", "", t.split("e")[0]).strip("0") for t in (got, repr(want[1]))]
        return float(got) == want[1] and (len(digits[0]) <= len(digits[1]) or abs(want[1]) < 1e-307)
    compare(folder, "csv_cases", CSV, cases, same)
    mistakes(folder, "csv", [
        ('csv.rows("a,b\\n\\"c,d")', "the quote that opens in row 2 is never closed"),
        ('csv.table("a,b\\n1,2\\n3")', "row 3 has 1 values, but the first row names 2 columns"),
        ('csv.table("a,a\\n1,2")', "two columns are both named 'a'"),
        ('csv.rows_with("a", ", ")', "the separator of a CSV file is one character"),
        ('csv.column(csv.table("a,b\\n1,2"), "c")', "there is no column 'c'; the columns are a, b"),
        ('csv.numbers(csv.table("a,b\\n1,2\\n1,two"), "b")', "'two' in column 'b', row 3, is not a number"),
        ('csv.from_table([{"a": 1}, {"b": 1}])', "entry 2 of the table has no 'a'"),
        ('csv.from_table([{"a": 1}, {"a": 1, "b": 1}])', "entry 2 of the table has names the first has not"),
    ])


# ------------------------------------------------------------ statistics, lists
STATISTICS = """import statistics as st
import lists
fn exactly(xs) {
    var out = []
    for x in xs { push(out, text(bits(x * 1.0))) }
    return join(out, " ")
}
for c in from_json(read("cases.json")) {
    if c[0] == "one" {
        let xs = c[1]
        print(exactly([st.median(xs), st.quantile(xs, c[2]), st.variance(xs), st.deviation(xs), st.variance_of_all(xs), st.deviation_of_all(xs)]),
              exactly(st.quartiles(xs)))
    } else if c[0] == "two" {
        let l = st.line(c[1], c[2])
        print(exactly([st.covariance(c[1], c[2]), st.correlation(c[1], c[2]), l["slope"], l["intercept"]]))
    } else if c[0] == "means" { print(exactly([st.geometric_mean(c[1]), st.harmonic_mean(c[1]), st.weighted_mean(c[1], c[2])])) }
    else if c[0] == "normal" { print(exactly([st.normal_density(c[1], c[2], c[3]), st.normal_below(c[1], c[2], c[3]), st.normal_point(c[4], c[2], c[3])])) }
    else if c[0] == "often" { print(st.mode(c[1]), st.modes(c[1]), st.counts(c[1])) }
    else if c[0] == "steps" {
        var n = []
        for h in st.histogram(c[1], c[2]) { push(n, h["count"]) }
        print(n)
    } else if c[0] == "sort" { print(lists.sorted(c[1]), lists.order(c[1]), lists.reversed(c[1])) }
    else { print(lists.sorted_by(c[1], "k")) }
}
"""


def statistic(folder):
    import numpy
    cases = []

    def many(n):
        kind = RNG.randrange(5)
        if kind == 0: return [RNG.randint(-20, 20) for _ in range(n)]
        if kind == 1: return [RNG.gauss(0, 1) for _ in range(n)]
        if kind == 2: return [1e9 + RNG.random() for _ in range(n)]          # near each other, far from 0
        if kind == 3: return [RNG.uniform(-1, 1) * 10 ** RNG.randint(-6, 6) for _ in range(n)]
        return [round(RNG.uniform(0, 100), 2) for _ in range(n)]
    for _ in range(CASES):
        n = RNG.choice([2, 3, 4, 5, 10, 60])
        xs, ys, p = many(n), many(n), RNG.choice([0, 1, 0.5, 0.9, RNG.random()])
        size = max(map(abs, xs))
        quarters = statistics.quantiles(xs, n=4, method="inclusive")
        spread = [statistics.variance(xs), statistics.stdev(xs), statistics.pvariance(xs), statistics.pstdev(xs)]
        cases.append((["one", xs, p], [(statistics.median(xs), size), (float(numpy.quantile(xs, p)), size)]
                      + [(v, 0) for v in spread] + [(q, size) for q in quarters]))
        if len(set(xs)) > 1 and len(set(ys)) > 1:
            # worked out in fractions: Python's own covariance loses digits when values are near each other
            fx, fy = [Fraction(x) for x in xs], [Fraction(y) for y in ys]
            mx, my = sum(fx) / n, sum(fy) / n
            xy = sum((x - mx) * (y - my) for x, y in zip(fx, fy))
            xx, yy = sum((x - mx) ** 2 for x in fx), sum((y - my) ** 2 for y in fy)
            r, slope = float(xy) / math.sqrt(xx) / math.sqrt(yy), xy / xx
            steep = math.sqrt(yy / xx)
            cases.append((["two", xs, ys], [(float(xy / (n - 1)), 100 * math.sqrt(xx * yy)), (r, 100), (float(slope), 100 * steep),
                                            (float(my - slope * mx), max(map(abs, ys)) + 100 * size * steep)]))
        up, weights = [abs(x) + 0.01 for x in xs], [RNG.random() + 0.001 for _ in xs]
        cases.append((["means", up, weights], [(statistics.geometric_mean(up), 0), (statistics.harmonic_mean(up), 0), (statistics.fmean(up, weights), 0)]))
        d = statistics.NormalDist(RNG.uniform(-5, 5), RNG.uniform(0.1, 9))
        x, p = d.mean + d.stdev * RNG.uniform(-9, 9), RNG.choice([RNG.random(), 10 ** RNG.uniform(-12, -1)])
        z = (d.mean - x) / d.stdev / math.sqrt(2)
        cases.append((["normal", x, d.mean, d.stdev, p], [(d.pdf(x), 0), (math.erfc(z) / 2, 0), (d.inv_cdf(p), abs(d.mean) + 9 * d.stdev)]))
        few = [RNG.choice(["a", "b", "அ", "", "7"]) for _ in range(n)] if RNG.random() < 0.5 else [RNG.randint(1, 4) for _ in range(n)]
        plain = lambda v: shown(v) if isinstance(v, list) else str(v)   # noqa: E731
        cases.append((["often", few], f"{statistics.mode(few)} {plain(statistics.multimode(few))} {shown(dict(collections.Counter(few)))}"))
        steps = RNG.randint(1, 7)
        if len(set(xs)) > 1:
            cases.append((["steps", xs, steps], plain([int(k) for k in numpy.histogram(xs, steps)[0]])))
        some = ["".join(RNG.choice("abAB தமி👩é") for _ in range(RNG.randint(0, 3))) for _ in range(RNG.randint(0, 9))]
        some = some if RNG.random() < 0.5 else [RNG.randint(-9, 9) for _ in range(RNG.randint(0, 20))]
        cases.append((["sort", some], f"{plain(sorted(some))} {plain(sorted(range(len(some)), key=some.__getitem__))} {plain(some[::-1])}"))
        table = [{"k": RNG.randint(1, 4), "n": k} for k in range(RNG.randint(0, 6))]
        cases.append((["by", table], plain(sorted(table, key=lambda e: e["k"]))))

    def same(got, want):
        if isinstance(want, str):
            return got == want
        values = [struct.unpack("d", struct.pack("q", int(b)))[0] for b in got.split()]
        # want: (value, the size of the numbers it came from): rounding those can change it
        return len(values) == len(want) and all(
            math.isclose(g, w, rel_tol=2e-12, abs_tol=4e-15 * size) for g, (w, size) in zip(values, want))
    compare(folder, "statistics_cases", STATISTICS, cases, same)
    mistakes(folder, "statistics", [
        ("statistics.median([])", "a median needs at least 1 value(s), not 0"),
        ("statistics.variance([1])", "a variance needs at least 2 value(s), not 1"),
        ("statistics.quantile([1, 2], 90)", "the part must be from 0 to 1, not 90; the 90th percentile is 0.9"),
        ("statistics.correlation([1, 2], [1])", "the lists must be as long as each other, not 2 and 1"),
        ("statistics.correlation([1, 2], [3, 3])", "a list of equal values has no correlation"),
        ("statistics.line([1, 1], [3, 4])", "the x values are all equal"),
        ("statistics.geometric_mean([1, -1])", "a geometric mean needs numbers above 0, not -1"),
        ("statistics.harmonic_mean([1, 0])", "a harmonic mean needs numbers above 0, not 0"),
        ("statistics.weighted_mean([1, 2], [1, -1])", "the weights add up to 0"),
        ("statistics.histogram([1, 2], 0)", "a histogram needs at least 1 step, not 0"),
        ("statistics.normal_point(1, 0, 1)", "the part must be between 0 and 1, not 1"),
        ("statistics.normal_below(1, 0, 0)", "the deviation must be above 0, not 0"),
        ('statistics.median([1, "a"])', "only a list of numbers or a list of text can be put in order, and this one has a int and a text"),
    ])
    mistakes(folder, "lists", [
        ('lists.sorted(["a", 1])', "this one has a text and a int"),
        ("lists.sorted([true, false])", "only a list of numbers or a list of text can be put in order"),
    ])


# ------------------------------------------------------------ text
TEXTS = r"""import texts
fn one_line(t) { return replace(replace(text(t), "\n", "⏎"), "\r", "␍") }
for c in from_json(read("cases.json")) {
    if c[0] == "letters" { print(one_line(texts.letters(c[1])), texts.size(c[1]), one_line(texts.reversed(c[1]))) }
    else if c[0] == "width" { print(texts.width(c[1])) }
    else if c[0] == "pad" {
        let (t, n) = 0
    } else if c[0] == "wrap" { print(texts.wrap(c[1], c[2])) }
    else if c[0] == "cut" { print(one_line([texts.shorten(c[1], c[2]), texts.wrap(c[1], c[2])]), texts.width(texts.shorten(c[1], c[2])) <= c[2]) }
    else if c[0] == "number" { print(texts.decimals(c[1], c[2]), texts.thousands(texts.decimals(c[1], c[2]))) }
    else if c[0] == "pieces" {
        let t = c[1]
        let p = c[2]
        print(one_line([texts.starts_with(t, p), texts.ends_with(t, p), texts.without_start(t, p), texts.without_end(t, p), texts.count(t, p),
              texts.positions(t, p), texts.split_first(t, p), texts.split_last(t, p), texts.replace_first(t, p, "<>"), texts.part(t, c[3], c[4]),
              texts.repeat(p, c[3]), texts.trim_start(t), texts.trim_end(t)]))
    }
}
"""
TEXTS = TEXTS.replace("""        let (t, n) = 0
""", """        let t = c[1]
        let n = c[2]
        print(one_line([texts.left(t, n), texts.right(t, n), texts.centre(t, n), texts.left_with(t, n, "."), texts.right_with(t, n, "0")]))
""")
# letters as Unicode's rules part them, checked by hand
KNOWN = [["த", "மி", "ழ்"], ["க்", "ஷ"], ["கொ", "டு"], ["हि", "न्दी"], ["क्ष", "त्रि", "य"], ["न", "म", "स्ते"], ["ক্ষ", "মা"], ["क्", "a"],
         ["👩‍🌾", "a"], ["👨‍👩‍👧‍👦"], ["🇮🇳", "🇫🇷"], ["🇮🇳", "🇮"], ["🇳🏽", "🇳"], ["⃣\u200d", "👍"], ["👍🏽", "👍"], ["❤️", "❤"], ["1️⃣"], ["é", "é"], ["\r\n", "\n", "a"], ["한", "국"], ["ก", "ำ"][:1]]


def texts(folder):
    words = ["தமிழ்", "மொழி", "க்ஷ", "ஸ்ரீ", "हिन्दी", "क्षत्रिय", "नमस्ते", "বাংলা", "తెలుగు", "മലയാളം", "ಕನ್ನಡ", "日本語", "한국", "Nunn", "a", "é", "e\u0301",
             "👩‍🌾", "🇮🇳", "👍🏽", "❤️", "😀", "1️⃣", "👨‍👩‍👧", "ab", "x-y", "I", "naïve"]
    bits = [ch for w in words for ch in w] + ["\u200d", "\u200c", " ", " ", "\r\n", "\n", "्", "क", "र", "ष", "்", "ி", "🇮", "🇳", "🏽", "\ufe0f"]
    cases, mixed = [], []
    for known in KNOWN:
        cases.append((["letters", "".join(known)], f"{shown(known)} {len(known)} {one_line(''.join(known[::-1]))}"))
    for _ in range(CASES):
        mixed.append("".join(RNG.choice(words + bits) for _ in range(RNG.randint(0, 8))))
    # Unicode's own rules as node has them (from 15.1, when क्ष became one letter)
    node = "const t=JSON.parse(require('fs').readFileSync(0));const s=new Intl.Segmenter('en');" \
           "console.log(JSON.stringify([process.versions.unicode,t.map(x=>[...s.segment(x)].map(p=>p.segment))]))"
    try:
        version, parted = json.loads(subprocess.run(["node", "-e", node], input=json.dumps(mixed), capture_output=True, text=True, check=True, encoding="utf-8").stdout)
    except (OSError, subprocess.CalledProcessError, ValueError):
        version, parted = "0", []
    if float(version) >= 15.1:
        # (a virama after or before another sign is no writing in any language, and Unicode's versions differ on it)
        def odd(t):
            plain = t.replace("\u200d", "")
            signs = [unicodedata.category(c)[0] == "M" for c in plain] + [False]
            return any(c in "\u094d\u09cd\u0acd\u0b4d\u0c4d\u0d4d" and (signs[i + 1] or i > 0 and signs[i - 1]) for i, c in enumerate(plain))
        for t, want in zip(mixed, parted):
            if odd(t): continue
            cases.append((["letters", t], f"{shown(want)} {len(want)} {one_line(''.join(want[::-1]))}"))
    else:
        print(f"(letters: no node with Unicode 15.1 here ({version}); only the known ones are checked)")
    wide = [chr(c) for c in range(0x20, 0x40000) if unicodedata.category(chr(c)) not in ("Cn", "Cc", "Cf", "Cs", "Mn", "Me", "Mc")]
    for t in RNG.sample(wide, min(len(wide), 4 * CASES)) + [chr(c) for c in range(0x2300, 0x2c00) if unicodedata.category(chr(c)) != "Cn"]:
        cases.append((["width", t], str(2 if unicodedata.east_asian_width(t) in "WF" else 1)))
    for t, n in (("தமிழ்", 3), ("🇮🇳", 2), ("❤️", 2), ("👨‍👩‍👧", 2), ("e\u0301", 1), ("日本", 4), ("", 0), ("1️⃣", 2), ("🏽", 2)):
        cases.append((["width", t], str(n)))
    latin = "aéBß Ωк-,."
    for _ in range(CASES):
        t, n = "".join(RNG.choice(latin) for _ in range(RNG.randint(0, 9))), RNG.randint(0, 14)
        gap = max(0, n - len(t))
        cases.append((["pad", t, n], shown([t.ljust(n), t.rjust(n), " " * (gap // 2) + t + " " * (gap - gap // 2), t.ljust(n, "."), t.rjust(n, "0")])))
        line, n = [" ".join("".join(RNG.choice(latin.replace(" ", "")) for _ in range(RNG.randint(1, 9))) for _ in range(RNG.randint(0, 12))) for _ in "ab"], RNG.randint(9, 40)
        want = [w for ln in line for w in textwrap.wrap(ln, n, break_on_hyphens=False) or [""]]
        cases.append((["wrap", "\n".join(line), n], shown(want)))
        cases.append((["cut", " ".join(RNG.choice(words + ["வணக்கம்உலகம்", "日本語日本語日本語"]) for _ in range(RNG.randint(0, 6))), RNG.randint(2, 9)], ("cut",)))
        x, digits = RNG.choice([RNG.uniform(-1000, 1000), RNG.uniform(-1e13, 1e13), RNG.randint(-99999, 99999) / 1000, RNG.random() * 1e-5, 0.999999, 1e15 / 3, 2.0, -0.0004, 0.5, 2.5, 0.125, 1e-300, RNG.randint(0, 99999) / 64]), RNG.randint(0, 15)
        want = f"{x:.{digits}f}"
        cases.append((["number", x, digits], f"{want} " + re.sub(r"^-?[0-9]+", lambda m: f"{int(m[0]):,}" if int(m[0]) else m[0], want)))
        t, p = "".join(RNG.choice("ab தமி👩 \t\n") for _ in range(RNG.randint(0, 9))), RNG.choice(["a", "ab", "b", " ", "த", "aa", "👩"])
        i, j = RNG.randint(0, 5), RNG.randint(0, 11)
        last = t.rpartition(p)
        at = [m.start() for m in re.finditer(re.escape(p), t)]
        values = [t.startswith(p), t.endswith(p), t.removeprefix(p), t.removesuffix(p), t.count(p), at, [t.partition(p)[0], t.partition(p)[2]],
                  [last[0], last[2]], t.replace(p, "<>", 1), t[i:j], p * i, t.lstrip(), t.rstrip()]
        cases.append((["pieces", t, p, i, j], "[" + ", ".join(yes(v) if isinstance(v, bool) else shown(v) if isinstance(v, str) else
                                                               "[" + ", ".join(shown(k) if isinstance(k, str) else str(k) for k in v) + "]" if isinstance(v, list) else str(v)
                                                               for v in values) + "]"))
    inputs = iter([c for c, w in cases if w == ("cut",)] * 3)

    def same(got, want):
        if isinstance(want, str):
            return got == want
        # nothing lost or added, no line too long, no letter cut
        _, t, n = next(inputs)
        listed, fits = got.rsplit(" ", 1)
        short, *lines = [x.replace('\\"', '"') for x in listed[2:-3].replace('", ["', '", "', 1).split('", "')]
        whole = "".join(t.split())
        return (fits == "true" and "".join("".join(lines).split()) == whole and (short == t or short.endswith("…") and t.startswith(short[:-1]))
                and all(not unicodedata.category(x[0]).startswith("M") and x[0] != "\u200d" for x in lines if x))
    compare(folder, "texts_cases", TEXTS, cases, same)
    mistakes(folder, "texts", [
        ('texts.right_with("a", 5, "ab")', "padding needs one letter that is one column wide, not 'ab'"),
        ('texts.repeat("a", -1)', "text cannot be repeated -1 times"),
        ('texts.shorten("a", 0)', "text cannot be shortened to 0 columns"),
        ('texts.wrap("a", 1)', "lines of 1 columns are too short"),
        ('texts.positions("a", "")', "an empty piece is everywhere"),
        ('texts.split_last("a", "")', "text cannot be split at an empty separator"),
        ('texts.split_any("a", [",", ""])', "text cannot be split at an empty separator"),
        ('texts.replace_all("a", {"": "b"})', "an empty piece cannot be replaced"),
        ('texts.decimals(1, 16)', "a number is written with 0 to 15 digits after the point, not 16"),
        ('texts.lakhs("12a4")', "'12a4' is not a number written in digits"),
        ('texts.thousands("1.2.3")', "'1.2.3' is not a number written in digits"),
    ])


# ------------------------------------------------------------ linear algebra
LINEAR = """import linear
fn exactly(xs) {
    var out = []
    for x in xs {
        if type(x) == "list" or type(x) == "tensor" { push(out, exactly(x)) } else { push(out, text(bits(x * 1.0))) }
    }
    return join(out, " ")
}
for c in from_json(read("cases.json")) {
    if c[0] == "solve" { print(exactly(linear.solve(c[1], c[2])), exactly(linear.solve(tensor(c[1]), tensor(c[2])))) }
    else if c[0] == "inverse" { print(exactly(linear.inverse(c[1]))) }
    else if c[0] == "det" { print(exactly([linear.determinant(c[1])])) }
    else if c[0] == "exact" { print(linear.determinant(c[1])) }
    else { print(exactly(linear.least_squares(c[1], c[2]))) }
}
"""


def exact_solve(a, b):
    """x and the determinant in fractions (None when there is no x); b is a list of rows."""
    n = len(a)
    m = [[Fraction(v) for v in ra] + [Fraction(v) for v in rb] for ra, rb in zip(a, b)]
    det = Fraction(1)
    for k in range(n):
        at = next((i for i in range(k, n) if m[i][k]), None)
        if at is None: return None, Fraction(0)
        if at != k: m[k], m[at], det = m[at], m[k], -det
        det *= m[k][k]
        m[k] = [v / m[k][k] for v in m[k]]
        for i in range(n):
            if i != k and m[i][k]:
                f = m[i][k]
                m[i] = [v - f * w for v, w in zip(m[i], m[k])]
    return [row[n:] for row in m], det


def linear(folder):
    import numpy
    cases = []

    def matrix(rows, cols):
        kind = RNG.randrange(4)
        one = {0: lambda: RNG.randint(-9, 9), 1: lambda: RNG.gauss(0, 1), 2: lambda: RNG.uniform(-1, 1) * 10 ** RNG.randint(-4, 4),
               3: lambda: RNG.choice([0, 0, 1, -1, 2.5])}[kind]
        return [[one() for _ in range(cols)] for _ in range(rows)]

    def flat(x): return [float(v) for row in x for v in row]
    for _ in range(CASES // 2):
        n = RNG.choice([1, 2, 3, 3, 4, 5, 8])
        a, wide = matrix(n, n), RNG.choice([0, 1, 3])
        b = matrix(n, wide or 1)
        x, det = exact_solve(a, b)
        big = float(numpy.prod([max(1e-300, numpy.linalg.norm(r)) for r in a]))
        cases.append((["det", a], ([float(det)], big * n)))
        if x and numpy.linalg.cond(a) < 1e10:
            inv, _ = exact_solve(a, [[int(i == j) for j in range(n)] for i in range(n)])
            # rounding a and b themselves can change x this much
            loose = numpy.linalg.cond(a) * n
            want = flat(x)
            cases.append((["solve", a, b if wide else [r[0] for r in b]], (want * 2, loose * max(map(abs, want)))))
            cases.append((["inverse", a], (flat(inv), loose * max(map(abs, flat(inv))))))
        whole = [[RNG.randint(-30, 30) for _ in range(n)] for _ in range(n)]
        if n < 6: cases.append((["exact", whole], str(exact_solve(whole, whole)[1])))
        wide = RNG.randint(1, 4)
        a = matrix(wide + RNG.randint(0, 6), wide)
        b = matrix(len(a), 1)
        if numpy.linalg.matrix_rank(a) == wide and numpy.linalg.cond(a) < 1e5:
            at = list(zip(*a))
            normal = [[sum(Fraction(p) * Fraction(q) for p, q in zip(u, v)) for v in at] for u in at]
            right = [[sum(Fraction(p) * Fraction(q[0]) for p, q in zip(u, b))] for u in at]
            want = flat(exact_solve(normal, right)[0])
            size = float(numpy.linalg.norm(b)) / float(numpy.linalg.svd(a)[1][-1])
            cases.append((["least", a, [r[0] for r in b]], (want, numpy.linalg.cond(a) * len(a) * size)))

    def same(got, want):
        if isinstance(want, str):
            return got == want
        values = [struct.unpack("d", struct.pack("q", int(v)))[0] for v in got.split()]
        return len(values) == len(want[0]) and all(math.isclose(g, w, rel_tol=1e-13, abs_tol=2e-15 * want[1]) for g, w in zip(values, want[0]))
    compare(folder, "linear_cases", LINEAR, cases, same)
    mistakes(folder, "linear", [
        ("linear.solve([[1, 2], [2, 4]], [1, 2])", "this matrix has no inverse: column 2 is made up of the columns before it"),
        ("linear.solve([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [1, 2, 3])", "column 3 is made up of the columns before it"),
        ("linear.inverse([[0]])", "this matrix has no inverse"),
        ("linear.inverse([[1, 2, 3], [4, 5, 6]])", "this needs a square matrix, not one of 2 by 3"),
        ("linear.solve([[1, 2], [3, 4]], [1, 2, 3])", "the matrix has 2 rows but the right side has 3"),
        ("linear.determinant([[1, 2], [3]])", "row 2 of the matrix has 1 numbers, not as many as the first"),
        ("linear.determinant([1, 2])", "a matrix is a list of rows"),
        ("linear.determinant([])", "the matrix is empty"),
        ("linear.solve(5, [1])", "a matrix is a list of rows, such as [[1, 2], [3, 4]], not 5"),
        ("linear.solve([[1]], 5)", "the right side is a list or a tensor, not 5"),
        ('linear.solve([["a", 2], [3, 4]], [1, 2])', "linear algebra needs plain numbers, not a"),
        ('linear.solve([[1, 2], [3, 4]], [1, "b"])', "linear algebra needs plain numbers, not b"),
        ("linear.least_squares([[1, 2]], [1])", "2 unknowns need at least 2 rows, not 1"),
        ("linear.least_squares([[1, 2], [2, 4], [3, 6]], [1, 2, 3])", "column 2 is made up of the columns before it"),
    ])


# a name here: what is checked, and the files of lib/ that docs/library.md must show
MODULES = {"dates": dates, "csv": csv_files, "statistics": statistic, "texts": texts, "linear": linear}
ALSO = {"statistics": ["lists"]}


# ------------------------------------------------------------ the package, the documentation
def package():
    listed = json.loads((LIB / "nunn.json").read_text(encoding="utf-8"))["files"]
    there = {p.relative_to(LIB).as_posix(): hashlib.sha512(p.read_bytes()).hexdigest()
             for p in LIB.rglob("*") if p.is_file() and p.name != "nunn.json" and not p.name.startswith(".")}
    if listed != there:
        wrong("lib/nunn.json is not up to date: python3 interpreter/nunn.py tools/package.nn lib")


def finding(folder):
    """lib/ is found by a program anywhere, a program's own file of that name comes first,
    and a changed library is refused."""
    prog = folder / "far" / "away" / "use.nn"
    prog.parent.mkdir(parents=True)
    prog.write_text("import dates\nprint(dates.weekday(dates.date(2026, 12, 25)))\n")
    copy = folder / "nunn"
    shutil.copytree(LIB, copy / "lib")
    shutil.copytree(ROOT / "interpreter", copy / "interpreter")
    shutil.copytree(ROOT / "selfhost", copy / "selfhost")
    (copy / "bin").mkdir()
    shutil.copy2(NUNNC, copy / "bin" / "nunnc")
    here = [sys.executable, str(copy / "interpreter" / "nunn.py")]
    there = str(copy / "bin" / "nunnc")
    mine = str(copy / "bin" / "nunnc-nn")
    built = subprocess.run([NUNNC, "build", str(copy / "selfhost" / "nunnc.nn"), "-o", mine], capture_output=True, text=True)
    if built.returncode:
        wrong("the compiler written in Nunn does not build: " + built.stderr)

    def says(what, want, checks):
        for who, cmd, good in (("interpreter", here, want), ("nunnc run", [there, "run"], want), ("nunnc check", [there, "check"], checks),
                               ("the Nunn compiler", [mine, "check"], checks),
                               ("the Nunn compiler, interpreted", here + [str(copy / "selfhost" / "nunnc.nn"), "check"], checks)):
            out = run(cmd + [str(prog)], cwd=folder)
            if good not in out:
                wrong(f"{what} ({who}): {out}")
    says("a program far away", "Friday\n", "ok")
    if run([mine, "ir", str(prog)]).split() != run([there, "ir", str(prog)]).split():
        wrong("the Nunn compiler's IR of a program with a library module is not nunnc's")
    changed = "package 'nunn-library' was changed: dates.nn is not the file that was packed"
    good = (LIB / "dates.nn").read_bytes()
    (copy / "lib" / "dates.nn").write_bytes(good + b" ")
    says("a changed library", changed, changed)
    (copy / "lib" / "dates.nn").write_bytes(good)
    (prog.parent / "dates.nn").write_text('fn date(a, b, c) { return 0 }\nfn weekday(d) { return "mine" }\n')
    says("the program's own dates.nn", "mine\n", "ok")


def documentation(folder, names):
    """docs/library.md: every public function has an example, and each prints what it says."""
    page = (ROOT / "docs" / "library.md").read_text(encoding="utf-8")
    pairs = re.findall(r"```nunn\n(.*?)```\s*```output\n(.*?)```", page, re.S)
    code = "\n".join(c for c, _ in pairs)
    for name in names:
        for fn in re.findall(r"^fn ([^\W_]\w*)\(", (LIB / f"{name}.nn").read_text(encoding="utf-8"), re.M):
            if f"{name}.{fn}(" not in code:
                wrong(f"docs/library.md has no example of {name}.{fn}()")
    for code, want in pairs:
        if not any(f"import {n}\n" in code for n in names):
            continue
        (folder / "example.nn").write_text(code, encoding="utf-8")
        for who, out in ways(folder, folder / "example.nn"):
            if out != want:
                wrong(f"an example in docs/library.md ({who}) prints:\n{out}--- not:\n{want}")


def main():
    names = sys.argv[1:] or list(MODULES)
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        package()
        finding(d)
        for name in names:
            work = d / ("work_" + name)
            work.mkdir()
            MODULES[name](work)
        documentation(d, names + [m for n in names for m in ALSO.get(n, [])])
        for f in sorted(LIB.glob("*.nn")):
            if run([NUNNC, "check", str(f)]).strip() != "ok":
                wrong(f"nunnc check lib/{f.name}: " + run([NUNNC, "check", str(f)]))
    print(f"the library ({', '.join(names)}): {BAD} wrong")
    sys.exit(1 if BAD else 0)


if __name__ == "__main__":
    main()
