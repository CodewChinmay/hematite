"""Check that running these test files by name runs every test of the workspace. Usage: test_files.py FILE..."""

import subprocess
import sys


def tests(files):
    lines = subprocess.check_output(["blood", "test", "--list", "--frozen", *files], text=True).splitlines()
    return {line for line in lines if not line.startswith(("ok ", "query"))}


missing = tests([]) - tests(sys.argv[1:])
if missing:
    sys.exit("These tests are in no part of the guarded run. Add their file to TEST_FILES in the Makefile:\n" + "\n".join(sorted(missing)))
