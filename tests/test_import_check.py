"""The import check of the setup names the package that fails, also when Python itself crashes."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("import_check", ROOT / "argon" / "import_check.py")
import_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(import_check)

CRASH = "import faulthandler\nfaulthandler._sigsegv()\n"  # a real segmentation fault


def packages(tmp_path, monkeypatch, **sources):
    """Small packages for the test, visible to this process and to the processes the check starts."""
    for name, source in sources.items():
        (tmp_path / f"{name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))


def test_each_failing_package_is_named(tmp_path, monkeypatch, capsys):
    packages(tmp_path, monkeypatch, zz_good="__version__ = '1.2'\n", zz_bad="raise ImportError('no good')\n",
             zz_crash=CRASH)
    failed = import_check.check_single(["zz_good", "zz_bad", "zz_crash", "zz_absent"], deep=False)
    out = capsys.readouterr().out
    assert failed == ["zz_bad", "zz_crash"]              # a package that is not installed and not needed is skipped
    assert "zz_good                      1.2" in out
    assert "FAILED  ImportError: no good" in out
    assert "zz_crash                     CRASHED" in out
    assert "zz_crash.py" in out                          # the file that was being imported at the crash


def test_a_crash_between_two_packages_is_found(tmp_path, monkeypatch, capsys):
    packages(tmp_path, monkeypatch, zz_first="", zz_second="import sys\nif 'zz_first' in sys.modules:\n    " +
             CRASH.replace("\n", "\n    "), zz_third="")
    monkeypatch.setattr(import_check, "MAIN", ("zz_first", "zz_third", "zz_second"))
    assert import_check.check_single(["zz_first", "zz_second", "zz_third"], deep=False) == []   # fine alone
    assert import_check.check_together([], deep=True) is False
    out = capsys.readouterr().out
    assert "while importing zz_second" in out
    assert "zz_second crashes when zz_first was imported before it" in out
    assert "in reverse order             OK" in out


def test_verdict():
    assert import_check.verdict(0, "") == ("", False)
    assert import_check.verdict(-11, "") == ("CRASHED (SIGSEGV)", True)
    assert import_check.verdict(1, "Traceback\nImportError: libfoo.so: cannot open\n") == \
        ("FAILED  ImportError: libfoo.so: cannot open", False)
    assert import_check.verdict(None, "")[0].startswith("NO ANSWER")


def test_gdb_output_is_reduced_to_the_crash():
    output = """warning: Loadable section ".note.gnu.property" outside of ELF segments
[Thread debugging using libthread_db enabled]
[New Thread 0x7fffe1a5c700 (LWP 2272)]

Program received signal SIGSEGV, Segmentation fault.
0x00007fffd2a1b2c4 in GOMP_parallel () from /proj/env/lib/libgomp.so.1
#0  0x00007fffd2a1b2c4 in GOMP_parallel () from /proj/env/lib/libgomp.so.1
#1  0x00007fffc81a0f10 in ?? () from /proj/env/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so
From                To                  Syms Read   Shared Object Library
0x00007ffff7bc8900  0x00007ffff7bd4e15  Yes (*)     /lib64/libpthread.so.0
0x00007fffd2a0d000  0x00007fffd2a3e000  Yes (*)     /proj/env/lib/libgomp.so.1
0x00007fffc0000000  0x00007fffc0030000  Yes (*)     /proj/env/lib/python3.12/site-packages/torch/lib/libgomp-a34b3233.so.1
(*): Shared library is missing debugging information.
"""
    lines = import_check.read_gdb(output)
    assert lines[0] == "Program received signal SIGSEGV, Segmentation fault."
    assert any(line.startswith("#1 ") and "libtorch_cpu.so" in line for line in lines)
    assert [line.strip() for line in lines if line.startswith("    ")] == [
        "/proj/env/lib/libgomp.so.1", "/proj/env/lib/python3.12/site-packages/torch/lib/libgomp-a34b3233.so.1"]
    assert not any("warning" in line or "libpthread" in line for line in lines)
    assert import_check.read_gdb("no crash here\n")[0] == "(under gdb the import did not crash)"
