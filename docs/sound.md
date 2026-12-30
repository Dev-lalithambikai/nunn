# Sound in AIOS

AIOS can play a sound file and record the microphone, for a voice model that listens. This
page says what to type, which laptops it should work on, and how the microphone is
protected. The decisions behind it are 330 to 336 in [README.md](README.md).

Status (30 Dec 2026): **works in the emulator, not tried on any real laptop.** An emulator
has one plain, well-known sound chip and no loudspeaker: it cannot show that a real laptop's
speaker is loud enough or that its built-in microphone is the one AIOS picks. It is on the
branch `wip/agent-p-sound` and not in the image for the laptop test of 4 January 2027. The
whole USB image with it passes every check of the workflow `laptop` (run 52769837233, on the
branch `wip/laptop-sound`; its **aios-usb-image** is the one to write to a stick for this).

## Three commands to try on a laptop

After the start (`aios:~#`), with the laptop's sound keys not on mute:

    aios-record a.wav 5       speak for 5 seconds; a red and white line at the top of the
                              screen says MICROPHONE OPEN as long as it listens
    aios-play a.wav           you should hear yourself
    aios-report               its line "sound" names the card and says what worked:
                              please photograph the screen

`aios-record` says how loud the loudest moment was. A few percent and more is speech; "that is
silence" means AIOS opened an input nobody speaks into. If the built-in microphone stays
silent, a USB headset or a headset in the socket may work: plug it in and try again.

An app that asks for the microphone (in a petal, the way every app will):

    mkdir /tmp/me; chown 2000 /tmp/me
    aios-petal me 2000 /tmp/me --socket /run/aios/mic/socket -- aios-mic listen 10

It waits, and a line tells you what to type. On the second screen (Alt+F2) type
`aios-mic yes 1`; the app then shows for 10 seconds how loud it is.

## Which laptops

| Computer | Playing | Recording |
|---|---|---|
| Laptops from about 2006 to 2018 with Intel HD Audio (Realtek, Conexant, IDT/Sigmatel, VIA, Analog Devices, Cirrus chips) | should work | should work |
| Newer Intel laptops (about 2019 on) with an HD Audio chip | should work | headset: should work. Built-in microphones are often digital and need Intel's firmware: **no** |
| Newer Intel laptops whose sound hangs on SoundWire, I2S or a "smart" amplifier | **no** or very quiet | **no** |
| AMD laptops | should work | headset: should work. Built-in microphones of Ryzen laptops (about 2020 on) mostly **no** |
| Any computer with a USB headset or USB microphone | should work | should work |
| Sound through HDMI | **no** (it needs a graphics driver, which AIOS does not have) | - |
| Bluetooth headsets | **no** | **no** |

"Should work" comes from what the drivers support; nobody has tried it. Where a sound device
has no driver that works, aios-report shows its two numbers (for example `8086:a0c8`), which
is enough to find out what it needs.

## What it added to the image

41 drivers, all ready-made from the same pinned Ubuntu package as the others. In MB, packed (what
the stick holds and the start reads) and unpacked (what they take in memory):

| | drivers | packed | unpacked |
|---|---|---|---|
| Linux's own sound core and Intel's controller | 10 | 0.5 | 1.9 |
| the chips: Realtek, Conexant, IDT/Sigmatel, VIA, Analog Devices, C-Media, Cirrus, Senary | 21 | 0.5 | 1.8 |
| HDMI | 4 | 0.1 | 0.3 |
| USB audio | 6 | 0.5 | 1.8 |
| `aios-sound`, our own program | - | 0.2 | 0.6 |

Together the image is 1.8 MB bigger (26.7 instead of 24.9 without the models; the whole
stick holds about 0.8 GB). On a computer without a sound device none of the drivers is loaded.
Reading and unpacking 1.8 MB more is all the start costs: 0.02 seconds in the emulator, more
from a slow stick.

## Intel's firmware: a proposal, not in the image

The built-in microphones of newer Intel laptops hang on a processor of their own, which needs a
program from Intel ("SOF firmware"). Ubuntu's package `firmware-sof-signed` holds them all:
9.0 MB to download, 13 MB unpacked; one laptop needs one file of 0.2 to 0.6 MB and a
"topology" of a few kilobytes, plus about twenty more drivers. Licence: the source code is
open (BSD 3-clause and others), but only the files signed by Intel run, and those come under
Intel's own licence: they may be passed on unchanged with its text, are not free software (Debian
keeps them in its non-free part), and the grant covers use with Intel's hardware. So it can be
done within about 15 MB, at the price of a program inside the computer that sits between the
microphone and AIOS and that nobody but Intel can change. For the founder to decide, when a
laptop needs it.

## How the microphone is protected

- **Closed to every app.** `/dev/snd`, where Linux keeps the sound card, is not in any petal,
  and outside a petal only the owner (root) may open it.
- **One yes, one listening.** An app can only ask, through one socket the owner gives its
  petal. The owner sees which app and for how long, and types yes or no at the console.
  A yes is for that app, once, at most 300 seconds. After a no the app cannot ask for ten
  minutes; one app listens at a time.
- **A sign on the screen.** The program that opens the microphone draws the line first and
  redraws it ten times a second, on whichever screen is being looked at. While it stands, no
  program can write to that screen except in short moments (0.015 of every 0.1 s), so an app can
  neither wipe the sign nor make it black on black for longer. If something keeps covering it
  all the same, or graphics cover the text screen, the microphone closes.
- **It closes.** After the time; with `aios-mic stop`; when the app ends; when the guard ends.
  Then the sound card's own microphone switch is off too.
- **Nothing in the background, nothing kept.** No recording is written except by
  `aios-record` under the name you type, and only when it is finished (Ctrl+C: nothing). It
  never replaces a file. `aios-mic log` says who listened and when, never what.

What it cannot do: an app that was given your yes hears you for that time and may keep or
pass on (through the Data Gate, if you allow that as well) what it heard. Whoever is root on
the console can open the sound card directly. Any app can see that sound is in use
(`/proc/asound`), not what is heard. The sign is on the text screen: with the screen
off, or on a serial console, there are only the lines at the beginning and the end. And a microphone hears what the room hears, the laptop's own loudspeaker too: what another
app *plays* never goes to a listener inside the computer, but it does through the air.

## For a program that listens (the voice model)

Connect to `/run/aios/mic/socket`, send the line `listen SECONDS` (1 to 300) and read one line.
`no WHY` is the end. `yes SECONDS` is followed by the sound: 16,000 samples a second, mono,
signed 16-bit, little-endian, 1,600 bytes every 0.05 s, until the connection closes. In Nunn:
`hear()` in [aios-mic.nn](../aios/lotus/aios-mic.nn). Read as fast as it comes: an app that does
not take its sound for a second longer than the buffers hold loses the microphone. Files from
`aios-record` have the same samples in a WAV file, which Nunn's `read("a.wav")` opens.

## Tests

`tests/check_sound.py` (workflow `sound`) starts the image in QEMU with an Intel HD Audio card,
a USB card and none; `tests/attack/fuzz_mic.py` attacks the guard with apps in real petals.
