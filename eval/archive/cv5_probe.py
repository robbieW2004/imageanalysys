"""Probe OpenCV calls whose output shape may differ between 4 and 5."""
import ast, os, sys, collections
calls = collections.Counter()
for root, _, files in os.walk(sys.argv[1]):
    for f in files:
        if f.endswith(".py"):
            t = ast.parse(open(os.path.join(root, f), encoding="utf-8").read())
            for n in ast.walk(t):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id in ("cv", "cv2"):
                    calls[n.func.attr] += 1
print(sorted(calls))
