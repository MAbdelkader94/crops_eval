"""Import test of the installed packages (used by argon/setup_env.sh and argon/diagnose.sh).

Each package is imported in a Python process of its own, so that a package that crashes Python
(segmentation fault) is named instead of taking the whole check down. Then the main packages are
imported together in one process, as the code does.

    python argon/import_check.py            the check at the end of the setup
    python argon/import_check.py --deep     with the place of each crash (the diagnosis)
"""
import argparse
import importlib.util
import os
import re
import shutil
import signal
import subprocess
import sys

# The packages the code imports, in the order of the check of the first setup
MAIN = ("numpy", "pandas", "pyarrow", "rasterio", "geopandas", "sklearn", "matplotlib", "torch", "torchvision",
        "terratorch", "segmentation_models_pytorch", "lightgbm", "earthaccess", "huggingface_hub")
# The same with the packages they load, each before the ones that need it. The extra ones are tested
# when they are installed, to see where a crash comes from
SINGLE = ("numpy", "scipy", "pandas", "pyarrow", "yaml", "pyproj", "shapely", "pyogrio", "rasterio", "geopandas",
          "sklearn", "matplotlib", "h5py", "cv2", "skimage", "simsimd", "stringzilla", "albucore",
          "albumentations", "torch", "torchvision", "safetensors", "timm", "kornia_rs", "kornia", "torchmetrics",
          "lightning", "torchgeo", "diffusers", "pycocotools", "xarray", "rioxarray", "pydantic_core", "hf_xet",
          "terratorch", "segmentation_models_pytorch", "lightgbm", "earthaccess", "huggingface_hub")

ONE = """
import importlib, sys
name = sys.argv[1]
m = importlib.import_module(name)
v = getattr(m, "__version__", None)
if not isinstance(v, str):
    from importlib import metadata
    d = metadata.packages_distributions().get(name)
    v = metadata.version(d[0]) if d else ""
print("VERSION", v)
"""
ALL = """
import importlib, sys
for name in sys.argv[1:]:
    print("IMPORT", name, flush=True)
    importlib.import_module(name)
"""
# Libraries that exist in several copies in one environment and can disturb each other
LIBS = re.compile(r"libgomp|libomp|libiomp|libstdc\+\+|openblas|libgfortran|libgdal|libproj|libgeos|libhdf5|"
                  r"libarrow|libparquet|libcrypto|libssl|libcurl|libtiff|libsqlite|lightgbm|libtorch_cpu|"
                  r"libc\.so|libc-|libgcc_s|libtbb|libmkl|libz\.so")
NOISE = ("warning:", "Missing separate debuginfos", "Dwarf Error", "[New Thread", "[Thread ", "Detaching", "Try: ",
         "Using host libthread_db", "[Inferior ")
TIMEOUT = 1800


def text(x):
    return x.decode(errors="replace") if isinstance(x, bytes) else (x or "")


def run(code, names, options=()):
    """Run the code in a new Python process. Gives (exit code or None for no answer, output, messages)."""
    cmd = [sys.executable, "-X", "faulthandler", *options, "-c", code, *names]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=TIMEOUT,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        return None, text(e.stdout), text(e.stderr)
    return p.returncode, p.stdout, p.stderr


def verdict(code, messages):
    """('', False) when the import worked. Else a short description, and True when Python itself crashed."""
    if code == 0:
        return "", False
    if code is None:
        return f"NO ANSWER after {TIMEOUT // 60} minutes", False
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        return f"CRASHED ({name})", True
    if code >= 0x80000000 or "Fatal Python error" in messages or "Windows fatal exception" in messages:
        return f"CRASHED (exit code {code:#x})", True
    lines = [line.strip() for line in messages.splitlines() if line.strip()]
    return "FAILED  " + (lines[-1][:200] if lines else f"exit code {code}"), False


def crash_place(messages, limit=14):
    """The lines Python prints when it crashes: the files that were being imported, innermost first."""
    lines = messages.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if "Fatal Python error" in line or "Windows fatal exception" in line), 0)
    keep = [line[:1500] if line.startswith("Extension modules") else line[:300]
            for line in lines[start:] if line.strip() and "<frozen importlib" not in line]
    return keep[:limit]


def last_loaded(code, names, n=8):
    """The modules that were completely loaded just before the crash."""
    _, _, messages = run(code, names, options=("-X", "importtime"))
    done = [line.split("|")[-1].strip() for line in messages.splitlines()
            if line.startswith("import time:") and "|" in line]
    return done[-n:]


def read_gdb(output):
    """The useful lines of what gdb prints: the signal, the backtrace, the libraries that can conflict."""
    lines = output.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if line.startswith(("Program received signal", "Program terminated with signal"))), None)
    if start is None:
        return ["(under gdb the import did not crash)"] + [line[:300] for line in lines[-4:]]
    out, libraries = [], False
    for line in lines[start:]:
        if line.startswith("From ") and "Shared Object Library" in line:
            libraries = True
            out.append("libraries in memory at the crash (the ones that exist in several copies):")
        elif libraries:
            if LIBS.search(line):
                out.append("    " + line.split()[-1])
        elif line.strip() and not line.startswith(NOISE):
            out.append(line[:300])
    return out[:150]


def native_backtrace(code, names):
    """Where the crash happens below the Python level (which library), when the debugger gdb is there."""
    gdb = shutil.which("gdb")
    if not gdb:
        return ["(gdb is not installed on this node: no backtrace below the Python level)"]
    cmd = [gdb, "-q", "-batch", "-ex", "run", "-ex", "bt 25", "-ex", "info sharedlibrary", "--args",
           sys.executable, "-c", code, *names]
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                           timeout=TIMEOUT, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return [f"(gdb did not finish: {type(e).__name__})"]
    return read_gdb(p.stdout)


def show(lines, indent="      "):
    for line in lines:
        print(indent + line)


def details(code, names):
    loaded = last_loaded(code, names)
    print("      last modules loaded before the crash: " + (", ".join(loaded) if loaded else "none"))
    print("      backtrace of gdb:")
    show(native_backtrace(code, names), indent="        ")


def partner(order, name):
    """The first package of the order that makes `name` crash when it is imported before it."""
    for other in order[:order.index(name)]:
        code, _, messages = run(ALL, [other, name])
        if verdict(code, messages)[1]:
            return other
    return None


def installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def check_single(names, deep=False, brief=False):
    """Import each package in a process of its own. Gives the names that fail.

    The place of a crash is printed for the first packages that crash only: the list is in the order of
    who loads whom, so the later ones mostly repeat the first one. `brief` prints no place at all.
    """
    failed, crashes = [], 0
    for name in names:
        if not installed(name):
            if name in MAIN:
                failed.append(name)
                print(f"  {name:28s} FAILED  not installed")
            continue
        code, out, messages = run(ONE, [name])
        what, crash = verdict(code, messages)
        if not what:
            version = next((line[8:] for line in out.splitlines() if line.startswith("VERSION ")), "")
            print(f"  {name:28s} {version}")
            continue
        failed.append(name)
        print(f"  {name:28s} {what}")
        crashes += crash
        if crash and not brief and crashes <= 6:
            show(crash_place(messages))
            if deep and crashes <= 2:
                details(ONE, [name])
    return failed


def check_together(failed_alone, deep=False, brief=False):
    """Import the main packages in one process, in the order of the code and in reverse. True when it works."""
    ok = True
    for label, order in (("in the order of the code", list(MAIN)), ("in reverse order", list(MAIN[::-1]))):
        code, out, messages = run(ALL, order)
        what, crash = verdict(code, messages)
        if not what:
            print(f"  {label:28s} OK")
            continue
        ok = False
        seen = [line.split()[1] for line in out.splitlines() if line.startswith("IMPORT ")]
        name = seen[-1] if seen else "?"
        print(f"  {label:28s} {what}   while importing {name}")
        if brief or name in failed_alone or name not in order:
            continue  # the place is shown above, with the package alone
        if crash:
            show(crash_place(messages))
        if crash and deep:
            other = partner(order, name)
            if other:
                print(f"      {name} crashes when {other} was imported before it")
                details(ALL, [other, name])
            else:
                print(f"      no pair of packages gives the crash: it takes the whole sequence up to {name}")
                details(ALL, order[:order.index(name) + 1])
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--deep", action="store_true", help="show where each crash happens (slower)")
    ap.add_argument("--only", nargs="*", metavar="PACKAGE",
                    help="import only these packages one by one (default: all), then the main ones together")
    ap.add_argument("--brief", action="store_true", help="one line per package, without the place of a crash")
    ap.add_argument("--failed-file", help="write the names of the packages that fail alone to this file")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    print(f"python {sys.version.split()[0]}   {sys.executable}")
    print("one package per process:")
    failed = check_single(SINGLE if a.only is None else a.only, a.deep, a.brief)
    print("the main packages in one process:")
    together = check_together(failed, a.deep, a.brief)
    if a.failed_file:
        with open(a.failed_file, "w", newline="\n") as f:
            f.write("\n".join(failed))
    if failed or not together:
        print("IMPORT CHECK FAILED" + (": " + ", ".join(failed) if failed else ": the packages load alone, not together"))
        if "OMP_NUM_THREADS" not in os.environ:
            print("The number of threads is not limited (OMP_NUM_THREADS is not set). On a login node this alone")
            print("makes Python fail with 'Cannot allocate memory' or a crash. Run first:   source argon/env.sh")
        return 1
    print("IMPORT CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
