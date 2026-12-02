"""Which machine native test programs are built for, shared by the compare_*.py scripts.

NUNN_TARGET is passed to `nunnc build --target`, and NUNN_EXEC says how to run that
machine's programs here (for example `qemu-riscv64`). Both empty: this machine.
"""
import os

TARGET = os.environ.get("NUNN_TARGET")
BUILD = ["--target", TARGET] if TARGET else []
EXEC = os.environ.get("NUNN_EXEC", "").split()


def _sockets(folder, names):
    """Socket files (left by programs that listen()) cannot be copied; leave them out."""
    import stat
    out = []
    for n in names:
        try:
            if stat.S_ISSOCK(os.lstat(os.path.join(folder, n)).st_mode):
                out.append(n)
        except OSError:
            pass
    return out


class SameStart:
    """Programs that write files keep them in an out/ folder next to them. A comparison runs
    a program twice (compiled, then interpreted); this puts that folder back as it was
    before the first run, so the second starts from the same files (a changed version of
    a test may delete a file the first run would otherwise have used up).

        start = SameStart(program_folder)
        ... first run ...
        start.again()
        ... second run ...
    """

    def __init__(self, folder):
        import shutil, tempfile
        self.out = os.path.join(str(folder), "out")
        self.saved = None
        if os.path.isdir(self.out):
            self.saved = tempfile.mkdtemp()
            shutil.copytree(self.out, os.path.join(self.saved, "out"), symlinks=True, ignore=_sockets)

    def again(self):
        import shutil
        if os.path.isdir(self.out):
            shutil.rmtree(self.out)
        if self.saved is not None:
            shutil.copytree(os.path.join(self.saved, "out"), self.out, symlinks=True)
            shutil.rmtree(self.saved)
            self.saved = None
