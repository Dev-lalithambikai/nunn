# Tools for writing Nunn

**With Nunn installed** ([install.md](install.md)), on Windows, Linux and Mac, in the folder of
your own programs:

| I want to | Type |
| --- | --- |
| run a program | `nunn hello.nn` |
| run my tests | `nunn test my_folder` |
| tidy my files | `nunn fmt my_folder` |
| find mistakes without running | `nunnc check hello.nn` |
| write Nunn in VS Code | see [below](#vs-code) |

Where this page says `python3 interpreter/nunn.py devtools/test.nn`, type `nunn test`; for
`devtools/fmt.nn`, `nunn fmt`. The prompt is not in the installed Nunn yet. (Have you a file
named just `test` or `fmt` in that folder? Then `nunn test` runs that file.)

**From this repository**, run these in its folder. Every line here starts with
`python3 interpreter/nunn.py`; with nunnc built, `compiler/target/release/nunnc run` does the
same and is many times faster.

| I want to | Type |
| --- | --- |
| try Nunn line by line | `python3 interpreter/nunn.py` |
| run my tests | `python3 interpreter/nunn.py devtools/test.nn my_folder` |
| tidy my files | `python3 interpreter/nunn.py devtools/fmt.nn my_folder` |
| write Nunn in VS Code | see below |
| watch a program run | `python3 interpreter/nunn.py --debug program.nn` ([guide, section 13](guide.md)) |

## The prompt

Type Nunn and see the answer. A line that is not finished goes on on the next one.

```text
nunn> let r = 2 m
nunn> π * r²
12.56637061 m²
nunn> fn half(n) {
...       return n / 2
...   }
nunn> half(7)
3.5
```

The up arrow brings back earlier lines, in later sessions too. Tab finishes a name. The same
name can be declared again. Ctrl-C stops what is running (a `sleep` ends first). `:v` shows
the variables, `:s first.nn` saves the lines that worked as a program, `:h` helps and `exit`
leaves.

## Tests

Put tests in a file beside the code whose name ends in `_test.nn`. A test is a function whose
name starts with `test_`. In such a file **a line that is only a value is a check, and
`false` fails**. For `shapes/area.nn`, this is `shapes/area_test.nn`:

```nunn
import area as area

fn test_circle() {
    round(area.circle(2), 3) == 12.566
    area.circle(0) == 0
    has([1, 2, 3], 4)
}

// stops: cannot use '+'
fn test_units() { 5 kg + 3 m }
```

Then `python3 interpreter/nunn.py devtools/test.nn shapes` says

```text
shapes/area_test.nn
  FAIL  test_circle
        line 6: has([1, 2, 3], 4)
  ok    test_units

1 passed, 1 failed
```

- A failed comparison also shows both sides, `left:` and `right:`.
- A test that stops with a mistake fails; the others still run.
- `// stops: some words` above a test says that it must stop, with a mistake that has these
  words in it.
- `--only circle` runs only the tests with that word in their name.
- `--with "compiler/target/release/nunnc run"` runs them compiled.
- Decimals are rarely equal to the last digit: write `abs(a - b) < 0.000001`.
- When a test failed, the program ends with status 1, for scripts. Two extra lines about
  `Passed` and `Failed` at the end are how it does that today.
- While it works there is a file `.nunn_..._test.nn` beside the test; it is removed again. A
  test that never ends is not stopped: press Ctrl-C.

## One layout

`devtools/fmt.nn` puts files in the standard layout: 4 spaces for each block, one space around
`+` and after commas, none around `.`, `..` and `^`, no more than one empty line, and comments
that follow each other under each other. It never moves a word to another line, and it checks
that the program means the same before it writes a file. A file with a mistake is left alone.

- `--check` changes nothing and names the files it would change (status 1 if there are any).
- `--show file.nn` prints the result only.

For many files build it once: `compiler/target/release/nunnc build devtools/fmt.nn -o nunn-fmt`.

## VS Code

Colours, brackets, snippets, mistakes with their hints while you type, F12 to a definition, a
function's signature while you write a call, names offered, Shift+Alt+F to tidy, and a button
that runs the file. It works without the internet.

1. In VS Code press Ctrl+Shift+P (Cmd+Shift+P on a Mac), type
   `Developer: Install Extension from Location`, press Enter.
2. Choose the folder `editor/vscode` in this repository, or in the installed Nunn. That one is
   on Windows `%LOCALAPPDATA%\Programs\Nunn\editor\vscode` (paste it in the window's address
   bar), on Linux and Mac `~/.local/share/nunn/editor/vscode`.
3. Open a `.nn` file.

Keep the repository where it is: the extension runs the tools in it. (If you copied the
extension elsewhere, put the repository's folder in the setting `nunn.home`.) To remove it,
use *Uninstall* in the Extensions list.

It uses nunnc when it is built (`cd compiler && cargo build --release`), else Python. For
files of more than a thousand lines, make the language server itself a program:
`compiler/target/release/nunnc build devtools/lsp.nn -o devtools/nunn-lsp`.

Snippets: type `fn`, `for`, `if`, `record`, `task` or `test` and press Tab. Signs have names:
`\pi` π, `\sqrt` √, `\dot` ·, `\sq` ², `\le` ≤; `sum` gives ∑(...).

If nothing happens, look at *View, Output, Nunn*.

## Not there yet

- Only one mistake at a time is shown, as nunnc does.
- The editor does not know which record `p` is in `p.x`: it goes to the first record with a
  field `x` in the file.
- No renaming of a name everywhere, no other editors, no step-by-step debugging inside VS Code
  (use `--debug` in a terminal).
- Run from this repository on a Mac (the installed `nunn test` and `nunn fmt` need none of
  this), give the test runner and the formatter full paths (`/Users/me/shapes`), and the
  test runner also `--with "python3 /full/path/interpreter/nunn.py"`. From the repository on Windows
  the test runner does not work. (Only Linux tells a Nunn program where it was started.)
- The prompt needs Python: a compiled Nunn has none.
