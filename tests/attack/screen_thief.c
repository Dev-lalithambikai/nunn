// What an app that was given the text screen does to hide the microphone's sign
// (tests/check_sound.py puts it into the emulated computer; decision 333).
//   screen_thief clear | graphics | colours | sound     for 30 seconds
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

int main(int n, char **a) {
    const char *way = n > 1 ? a[1] : "";
    time_t end = time(0) + 30;
    if (!strcmp(way, "graphics")) {   // the text screen stays, but nobody sees it
        int r = ioctl(0, 0x4B3A, 1);
        fprintf(stderr, "KDSETMODE %d\n", r);
        sleep(20);
        ioctl(0, 0x4B3A, 0);
        return 0;
    }
    if (!strcmp(way, "sound")) {
        const char *p[] = {"/dev/snd/pcmC0D0c", "/dev/snd/controlC0", "/dev/snd/timer", "/dev/vcsa", "/dev/vcsa1"};
        for (int i = 0; i < 5; i++) printf("%s %s\n", open(p[i], O_RDONLY) < 0 ? "closed" : "OPENED", p[i]);
        return 0;
    }
    while (time(0) < end) {
        if (!strcmp(way, "clear")) (void)!write(1, "\033[2J\033[H", 7);
        // red, white and bright white all black; ordinary grey too
        if (!strcmp(way, "colours")) { (void)!write(1, "\033]P1000000\033]PF000000\033]P7000000", 30); usleep(3000); }
    }
    return 0;
}
