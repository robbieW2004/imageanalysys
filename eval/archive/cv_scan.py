import ast, os, sys, cv2
missing = {}
for root, _, files in os.walk(sys.argv[1]):
    if "TruFor_main" in root or "noiseprint" in root.split(os.sep)[-1:]:
        pass
    for f in files:
        if not f.endswith(".py"):
            continue
        p = os.path.join(root, f)
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except SyntaxError:
            continue
        aliases = {"cv2"}
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.name == "cv2":
                        aliases.add(a.asname or "cv2")
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in aliases:
                if not hasattr(cv2, n.attr):
                    missing.setdefault(n.attr, []).append(f"{p}:{n.lineno}")
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) and isinstance(n.value.value, ast.Name) and n.value.value.id in aliases:
                mod = getattr(cv2, n.value.attr, None)
                if mod is not None and not hasattr(mod, n.attr):
                    missing.setdefault(f"{n.value.attr}.{n.attr}", []).append(f"{p}:{n.lineno}")
print(cv2.__version__)
for k, v in sorted(missing.items()):
    print(k, v[:4])
