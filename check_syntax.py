"""Quick syntax check — parse every .py file in the project."""
import ast
import glob
import sys

files = glob.glob("**/*.py", recursive=True)
errors = []
for f in files:
    if f == __file__ or "check_syntax" in f:
        continue
    try:
        with open(f) as fh:
            ast.parse(fh.read(), filename=f)
    except SyntaxError as e:
        errors.append(f"{f}: {e}")

if errors:
    for e in errors:
        print(f"FAIL: {e}", file=sys.stderr)
    sys.exit(1)
else:
    print(f"ALL {len(files)-1} FILES OK")
