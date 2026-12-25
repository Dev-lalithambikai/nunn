"""Packages of Nunn code (decision 170). A package is a folder whose nunn.json gives its
name, version, licence and the SHA-512 of every file in it; tools/package.nn writes it.
Importing from such a folder checks the files first: a changed one is refused. The same
rules are in compiler/src/package.rs and selfhost/packages.nn."""
import hashlib, json, os

MANIFEST = "nunn.json"
CHECKED = set()   # package folders whose files were all checked in this run

def library():
    """Nunn's own library (decision 270): the package in the folder lib at or above the
    folder of this file, in a list, or [] when there is none."""
    folder = os.path.realpath(__file__)
    while folder != os.path.dirname(folder):
        folder = os.path.dirname(folder)
        if os.path.exists(os.path.join(folder, "lib", MANIFEST)):
            return [os.path.join(folder, "lib")]
    return []

def sha512(path):
    h = hashlib.sha512()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def read_manifest(folder):
    """The manifest as a dict, or None when it is not one."""
    try:
        with open(os.path.join(folder, MANIFEST), encoding="utf-8") as fh:
            m = json.load(fh)
        fine = all(isinstance(m[k], str) and m[k] for k in ("name", "version", "licence")) and all(
            isinstance(h, str) and not f.startswith("/") and ".." not in f.split("/") for f, h in m["files"].items())
        return m if fine else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None

def problem(path, root, data):
    """What is wrong with importing the file at path, whose bytes are data: (message, hint),
    or None. root is the main program's folder: a program inside a package is its author's,
    at work on it, so that package's files are not checked."""
    folder = os.path.realpath(os.path.dirname(path))
    name = os.path.join(folder, os.path.basename(path))
    while not os.path.exists(os.path.join(folder, MANIFEST)):
        if folder == os.path.dirname(folder):
            return None
        folder = os.path.dirname(folder)
    home = os.path.realpath(root)
    if os.path.commonpath([home, folder]) == folder:
        return None
    m = read_manifest(folder)
    if m is None:
        return (f"the nunn.json of the package in folder '{os.path.basename(folder)}' is damaged",
                "it needs a name, a version, a licence and the SHA-512 of each file; tools/package.nn writes it")
    pack, files = m["name"], m["files"]
    rel = os.path.relpath(name, folder)
    if rel not in files:
        return (f"{rel} is not one of the files of package '{pack}'", "its nunn.json does not list it")
    changed = "get the package again; if you made the change yourself, pack it again with tools/package.nn"
    if hashlib.sha512(data).hexdigest() != files[rel]:
        return f"package '{pack}' was changed: {rel} is not the file that was packed", changed
    if folder not in CHECKED:
        for f, h in files.items():
            full = os.path.join(folder, f)
            if not os.path.isfile(full):
                return f"package '{pack}' is not complete: {f} is missing", "get the package again"
            if sha512(full) != h:
                return f"package '{pack}' was changed: {f} is not the file that was packed", changed
        CHECKED.add(folder)
    return None
