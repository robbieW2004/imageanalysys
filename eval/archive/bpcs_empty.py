import sys; sys.argv=['x', sys.argv[1], 'none', '0']
exec(open(sys.argv[1] + '/bpcs_eval.py').read().split('rng =')[0])
def empties(hs, k0, frac=0.05):
    n = 0; q = Q.RANDOM_BAND[k0]
    for h in hs:
        a, b1, b2 = Q._bins(h, k0); e = b1 * np.clip((b1 + 1) / (b2 + 1), 0.6, 1.6); fl = h[k0:].sum() * q
        if e - fl >= 30 and a <= fl + frac * (e - fl): n += 1
    return n
res = []
for i in range(102):
    img = load(i); best = 0
    for cname, ch in Q.channels_of(img).items():
        for coding in ('gray', 'binary'):
            hs = [np.bincount(Q.complexity_counts(Q.blocks(p)), minlength=113) for p in Q.bit_planes(ch, coding)]
            best = max(best, max(empties(hs, k) for k in Q.K_RANGE))
    res.append(best)
print('null: max planes near empty per image', np.bincount(res))
rng = np.random.default_rng(5); st = []
for i in range(24):
    img = load(i); k0 = [34, 28, 40, 45][i % 4]; coding = ["gray", "binary"][(i // 4) % 2]
    ch = Q.channels_of(img); c = "G" if "G" in ch else "Gray"; x = Q.embed(ch[c], b"", k0, coding, rng)
    hs = [np.bincount(Q.complexity_counts(Q.blocks(p)), minlength=113) for p in Q.bit_planes(x, coding)]
    st.append((k0, empties(hs, k0)))
print('stego full (k0, planes near empty)', st)
