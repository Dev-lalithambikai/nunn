# Nunn's own library

Everyday tools written in Nunn, in the folder `lib/`. A program anywhere can import them by
name; nothing is installed. Every example is a whole program, the box after it is what it
prints, and `tests/check_library.py` runs them all and compares the library with Python's
own modules on random inputs.

A file of your own with the same name, next to your program, comes first.

What Nunn has without any import: numbers, tensors and units, `read` and `write` for files,
`from_json`, `split`, `join`, `replace`, `trim`, `find`, `lower`, `upper`, `words`, `lines`,
`mean`, `sum`, `min`, `max`, and search by meaning (`store`, `vectors`). See [the guide](guide.md).

## Dates and times

`import dates`. A `Date` is a day (`d.year`, `d.month`, `d.day`); a `Moment` is a day and a
time in a zone. Zones are `"India"`, `"UTC"` or the time ahead of UTC, such as `"+05:30"`.
Zones that change their clocks in summer (Europe, America) are not known by name yet.

```nunn
import dates
let d = dates.date(2026, 12, 25)
print(d.year, dates.written(d), dates.weekday(d), dates.weekday_number(d))
print(dates.is_leap(2028), dates.is_leap(2100), dates.days_in_month(2028, 2))
print(dates.written(dates.add_days(d, 10)))
print(dates.written(dates.add_months(dates.date(2026, 1, 31), 1)))     // no 31 February: the last day
print(dates.written(dates.add_years(dates.date(2028, 2, 29), 1)))
print(dates.days_between(d, dates.date(2027, 1, 14)), "days to Pongal")
print(dates.age(dates.date(1994, 6, 15), d), "years old")
print(dates.week(d), dates.day_of_year(d))                             // the ISO week, and the day of 365
print(dates.day_number(d), dates.written(dates.from_day_number(0)))    // days since 1970
```

```output
2026 2026-12-25 Friday 5
true false 29
2027-01-04
2026-02-28
2029-02-28
20 days to Pongal
32 years old
[2026, 52] 359
20812 1970-01-01
```

Reading and writing dates. In a pattern `{day}` is 05 and `{d}` is 5; `{Month}` is December
and `{Mon}` is Dec; `{Weekday}` and `{Day}` the same; and `{year}`, `{month}`, and for moments
`{hour}`, `{h}` (1 to 12), `{am}`, `{minute}`, `{second}` and `{offset}`.

```nunn
import dates
let a = dates.read_date("2026-12-25")
let b = dates.read_date_as("25/12/2026", "dmy")        // day, month, year
let c = dates.read_date_as("25 Dec 2026", "dmy")
print(a == b, b == c)
print(dates.format(a, "{Weekday}, {d} {Month} {year}"))
```

```output
true true
Friday, 25 December 2026
```

Moments. India's clocks were an hour further ahead in the war years (1941 to 1945), and that
is counted. `dates.now("India")` is the time now and `dates.today("India")` the date.

```nunn
import dates
let m = dates.moment(dates.date(2026, 12, 25), 18, 30, 0, "India")
print(dates.written(m))
print(dates.written(dates.in_zone(m, "UTC")), dates.format(dates.in_zone(m, "-08:00"), "{h}:{minute} {am}"))
print(dates.written(dates.later(m, 6 h)))
let train = dates.read_moment("2026-12-26T07:15:00+05:30")
print(dates.between(m, train) to h)
print(dates.to_unix(m), dates.written(dates.from_unix(0, "India")))
print(dates.unix_now() > 1700000000, dates.now("India").zone, dates.today("India").year > 2025)
```

```output
2026-12-25T18:30:00+05:30
2026-12-25T13:00:00+00:00 5:00 am
2026-12-26T00:30:00+05:30
12.75 h
1798203600 1970-01-01T05:30:00+05:30
true India true
```

## CSV files

`import csv`. CSV files are tables as spreadsheets save them. A table is a list of maps, one
for each row, named by the file's first row; every value is text until you ask for numbers.
Values in quotes, with commas, new lines and quotes in them, are read as Excel writes them.

```nunn
import csv
csv.save("marks.csv", [{"name": "Divya", "marks": 88}, {"name": "Arun \"Ace\" K", "marks": 71.5}])
let marks = csv.load("marks.csv")
print(marks[1]["name"], csv.column(marks, "marks"))
print(mean(csv.numbers(marks, "marks")))
delete("marks.csv")
```

```output
Arun "Ace" K ["88", "71.5"]
79.75
```

Without a file: `table` reads text, `from_table` writes it. `rows` and `from_rows` work with
plain lists, for files without names in the first row or with rows of different lengths.

```nunn
import csv
let t = csv.table("city,people\nChennai,\"1,15,03,293\"\n")
print(t[0]["people"], csv.is_number(t[0]["people"]), csv.is_number("-2.5e3"))
print(csv.from_table([{"city": "Madurai", "note": "temples, food"}]))
print(csv.rows("a,b\nc\n"))
print(csv.from_rows([[1, 0.1, none], ["x", true, "y"]]))
```

```output
1,15,03,293 false true
city,note
Madurai,"temples, food"

[["a", "b"], ["c"]]
1,0.1,
x,true,y

```

Another sign between the values: `;` in much of Europe, a tab in .tsv files.

```nunn
import csv
print(csv.rows_with("a;b", ";"), csv.table_with("x\ty\n1\t2", "\t"))
print(csv.from_rows_with([["1,5", "2"]], ";"))
```

```output
[["a", "b"]] [{"x": "1", "y": "2"}]
1,5;2

```

## Statistics

`import statistics`. The mean is built in: `mean(xs)`. The rest takes numbers with units too:
the median of lengths is a length.

```nunn
import statistics
let marks = [71, 88, 64, 95, 88, 52]
print(mean(marks), statistics.median(marks), statistics.mode(marks))
print(statistics.modes([1, 1, 2, 2, 3]), statistics.counts(["yes", "no", "yes"]))
print(statistics.quartiles(marks), statistics.quantile(marks, 0.9))        // the 90th percentile
print(statistics.deviation(marks), statistics.variance(marks))             // of a sample: divided by n - 1
print(statistics.deviation_of_all(marks), statistics.variance_of_all(marks))
print(statistics.median([3 km, 800 m, 1.2 km]))
```

```output
76.33333333 79.5 88
[1, 2] {"yes": 2, "no": 1}
[65.75, 79.5, 88] 91.5
16.69331203 278.6666667
15.23883927 232.2222222
1.2 km
```

Two lists together, other means, and how values are spread:

```nunn
import statistics
let hours = [1, 2, 3, 4, 5]
let marks = [52, 60, 61, 75, 79]
print(statistics.correlation(hours, marks), statistics.covariance(hours, marks))
let l = statistics.line(hours, marks)
print(l["slope"] * 6 + l["intercept"], "expected after 6 hours")
print(statistics.weighted_mean([80, 60], [3, 1]))
print(statistics.geometric_mean([1.1, 1.3]), statistics.harmonic_mean([40 km/h, 60 km/h]) to km/h)
for step in statistics.histogram(marks, 3) { print(step["from"], "to", step["to"], "-", step["count"]) }
```

```output
0.9707723986 17.25
86.1 expected after 6 hours
75
1.195826074 48 km/h
52 to 61 - 2
61 to 70 - 1
70 to 79 - 2
```

The normal distribution, with a mean and a standard deviation:

```nunn
import statistics
print(statistics.normal_below(60, 50, 10))         // the part of all values below 60
print(statistics.normal_point(0.9, 50, 10))        // the value with nine tenths below it
print(statistics.normal_density(50, 50, 10))       // the height of the bell curve
```

```output
0.8413447461
62.81551566
0.03989422804
```

## Lists

`import lists` puts lists in order: numbers from the smallest, text by its characters'
Unicode numbers.

```nunn
import lists
print(lists.sorted([3, 1, 2]), lists.sorted(["Meena", "Arun", "Divya"]))
print(lists.sorted_by([{"name": "Divya", "marks": 88}, {"name": "Arun", "marks": 71}], "marks"))
print(lists.reversed(lists.sorted([3, 1, 2])), lists.order([30, 10, 20]))      // order: the positions
```

```output
[1, 2, 3] ["Arun", "Divya", "Meena"]
[{"name": "Arun", "marks": 71}, {"name": "Divya", "marks": 88}]
[3, 2, 1] [1, 2, 0]
```
