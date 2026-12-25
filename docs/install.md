# Install Nunn

For someone who has never programmed: five minutes, nothing else to install first, no
administrator rights. Nunn goes into your own folder and one command removes it again.

Windows 10 and 11 come first. Another computer: [Linux](#linux), [Mac](#mac),
[Android phone](phone-test.md).

> **Status (25 Dec 2026): there is no public download yet**, so the one-line installs below
> stop with "could not download" until the founder publishes the first release. Until then
> the packages are on GitHub, for anyone signed in there: open
> [Actions, platforms](https://github.com/Dev-lalithambikai/nunn/actions/workflows/platforms.yml?query=branch%3Amain+is%3Asuccess),
> choose the newest run, scroll to *Artifacts* and download `nunn-packages`. It is a .zip
> with the packages for every system and `SHA256SUMS` in it; unpack it and follow "From a
> file" for your system.

## Windows

1. Press the Windows key, type `powershell`, press Enter. A window opens in which you type
   commands; each one starts when you press Enter.
2. Paste this line (right-click pastes) and press Enter:

       irm https://raw.githubusercontent.com/Dev-lalithambikai/nunn/main/tools/install.ps1 | iex

3. Close that window, open PowerShell again and type `nunn --version`. It answers with
   Nunn's version. Now write [your first program](#your-first-program).

(The line downloads the script [tools/install.ps1](../tools/install.ps1) and runs it. You can
read it first.)

### From a file

1. Have `nunn-windows-x86-64.zip` on your computer. Right-click it, *Extract All*,
   *Extract*. (Opening the .zip without extracting it is not enough.)
2. In the new folder, open the folder `nunn` and double-click `install.cmd`.
3. Close the window it opened, open PowerShell and type `nunn --version`.

### When Windows warns you

**The Nunn files are not signed yet**, so Windows does not know who made them and says so.
With the one line you probably see no warning; that is no proof that a program is safe. With
a file from a browser you may meet:

- the browser: the download "isn't commonly downloaded" (Edge: *...*, then *Keep*),
- a box **"Open File - Security Warning"** with *Publisher: Unknown Publisher* and *Run*,
- a blue box **"Windows protected your PC"** with *Unknown publisher*.

They do not say that something bad was found, nor that the file is good. So before you go
on, make sure that you have the real file. In PowerShell, in the folder with the .zip:

    Get-FileHash nunn-windows-x86-64.zip

The long number must be the one beside `nunn-windows-x86-64.zip` in `SHA256SUMS`, from the
same page (big and small letters do not matter). If it is another one, delete
the file. If it is the same, you have the file this project made; whether you trust the project is your decision.
To go on, press *Run*, or in the blue box *More info*, then *Run anyway*. The one-line install compares
the number for you.

- **There is no "Run anyway"**: the computer belongs to a school or a company, or Windows
  11's *Smart App Control* is on. It blocks unsigned programs with no exception for one
  program. Do not turn it off for Nunn: on some versions of Windows it cannot be turned on
  again without installing Windows anew. Ask whoever looks after the computer, or wait for
  a signed Nunn.
- **An antivirus removes `nunn.exe`**: new, unsigned programs are sometimes taken for bad
  ones. Compare the number above, and please tell us which antivirus it was.

What signing would take is at the end of this page.

### What does not work on Windows yet

- `nunnc build`, which turns a program into a program file of its own (an .exe). Programs
  run with `nunn program.nn`.
- `dates.now()` and `dates.today()`: they stop with a message, as Nunn cannot ask Windows
  for the date yet. Everything else in [Nunn's own library](library.md) works.
- Local sockets, `listen()` and `connect()` with a path. Addresses on this machine and your
  own network work: `listen("tcp:127.0.0.1:5000")`.
- The AIOS programs in this repository (the AI service, the Lotus sandboxes): they are made
  for Linux.
- 32-bit Windows, and Windows 8 or older.

## Linux

1. Open a terminal.
2. Paste this line and press Enter:

       curl -fsSL https://raw.githubusercontent.com/Dev-lalithambikai/nunn/main/tools/install.sh | sh

3. Open a new terminal and type `nunn --version`.

It runs on distributions with glibc 2.17 or later: Ubuntu, Debian, Fedora, openSUSE, Arch
and others since about 2014. It does not run on Alpine, which has another C library.

**From a file**: with the package and `SHA256SUMS` in the same folder,

    tar -xzf nunn-linux-x86-64.tar.gz nunn/install.sh
    sh nunn/install.sh --from nunn-linux-x86-64.tar.gz

`nunnc build program.nn` makes a program file of its own. It needs a C compiler: on Ubuntu
and Debian `sudo apt install gcc`, on Fedora `sudo dnf install gcc`.

## Mac

The same line as on Linux, in the app *Terminal*. Only Macs with an Apple processor have a
package. `nunnc build` and the AIOS programs need Linux. The package is not signed by a
developer known to Apple; the one-line install does not run into that, but a package
downloaded with a browser may be stopped ("cannot be opened because the developer cannot be
verified"), so use the one line.

## Your first program

1. Make a folder for your programs, for example `nunn-programs` in your home folder. (Not
   the folder where Nunn is installed: an update replaces everything in it.)

       mkdir nunn-programs
       cd nunn-programs

2. Make the file `hello.nn`: `notepad hello.nn` on Windows, `nano hello.nn` on Linux and Mac.
   Write this in it and save it:

       print("வணக்கம்! Hello from Nunn")
       let weight = 70 kg * 9.8 m/s²
       print("My weight is", weight to N)

3. Run it:

       nunn hello.nn

   It prints:

       வணக்கம்! Hello from Nunn
       My weight is 686 N

If you write `70 kg + 9.8 m/s²` instead, Nunn tells you what is wrong before anything runs.
Go on with [Learn Nunn](guide.md): where it says `python3 interpreter/nunn.py first.nn`,
type `nunn first.nn`. `nunnc check hello.nn` looks for mistakes without running the program.
Dates, CSV files, statistics and more come with Nunn: `import dates` works in any program
([Nunn's own library](library.md)).

If something goes wrong:

- **"nunn is not recognized" or "command not found"**: open a new window; the old one does
  not know the new command yet.
- **"cannot read hello.nn"**: the prompt is in another folder. `cd nunn-programs` goes to
  yours; `dir` (Windows) or `ls` shows what is in it. Notepad may have named the file
  `hello.nn.txt`: when saving, put the name in quotes, `"hello.nn"`.
- **Boxes instead of Tamil letters on Windows**: the letters are right, but the window's
  font has none for them. Use *Windows Terminal* (it comes with Windows 11, and is free in
  the Microsoft Store for Windows 10).
- **Odd letters in a file after `nunn hello.nn > out.txt`** in the older Windows PowerShell:
  type `[Console]::OutputEncoding = [Text.Encoding]::UTF8` first.

## Test and tidy your programs

- **Tests**: a file whose name ends in `_test.nn` holds them. `hello_test.nn`:

      fn double(x) { return 2 * x }
      fn test_double() { double(21) == 42 }

  `nunn test .` runs the tests of all files in this folder (the dot means "this folder") and
  says which are right.
- **Tidy**: `nunn fmt hello.nn` puts the spaces and lines of a file in order.
- **A better editor**: Nunn has an extension for the free VS Code, which shows mistakes while
  you type. It is installed with Nunn; [Tools](tools.md#vs-code) says how to switch it on.

## Update and remove

- Update: run the install line again.
- Remove on Windows: press Windows+R, paste `%LOCALAPPDATA%\Programs\Nunn\uninstall.cmd`,
  press Enter.
- Remove on Linux and Mac: `sh ~/.local/share/nunn/install.sh --remove`

This removes Nunn and the line that made its command known. Your own programs stay.

## All packages

| Your computer | Package |
| --- | --- |
| Windows 10 or 11, 64-bit | `nunn-windows-x86-64.zip` |
| Linux, Intel or AMD, 64-bit | `nunn-linux-x86-64.tar.gz` |
| Linux, ARM, 64-bit (Raspberry Pi 4 or 5 with a 64-bit system) | `nunn-linux-arm64.tar.gz` |
| Mac with an Apple processor (M1 or later) | `nunn-macos-arm64.tar.gz` |
| Android phone | [docs/phone-test.md](phone-test.md) |

In each: `nunn`, `nunnc`, the examples, Nunn's own library (`lib/`), the tools (`devtools/`, with the parts of `selfhost/`
they are made of), the VS Code extension (`editor/vscode/`), these pages and the installer.

## What the installer does

It downloads the package and `SHA256SUMS` from this repository's newest release and stops,
with nothing installed, when the package's SHA-256 is another one. That finds a damaged or
exchanged download. It cannot find a release exchanged by someone who has taken over the
GitHub account, since the numbers come from the same place; only a signature can.

| | Windows | Linux and Mac |
| --- | --- | --- |
| Nunn, its library, the examples, the tools, the uninstaller | `%LOCALAPPDATA%\Programs\Nunn` | `~/.local/share/nunn` |
| The commands `nunn` and `nunnc` | your `Path` gets that folder | links in `~/.local/bin`, and a line in your shell's file if that folder is not in `PATH` |

## For the project: what signing would take

- **Windows.** A code-signing certificate in the name of a person or company whose identity
  the seller has checked, with its key in a hardware token or an online signing service,
  for a yearly or monthly fee. Every release is then signed (`signtool`, one step in
  `.github/workflows/platforms.yml`). The warning names the publisher at once; it goes away
  only as Microsoft's SmartScreen sees enough people use the signed files.
- **Mac.** An Apple Developer membership (a yearly fee), then `codesign` and Apple's
  notarization for each release.
- **All systems, without a fee.** Nunn's own signature (aios/lotus/signing.nn) over
  `SHA256SUMS`, with the public key in the install scripts and the secret key only on the
  founder's computer. Windows would still warn.
