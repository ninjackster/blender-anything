#!/usr/bin/env python3
"""Cameras from a phone video, a few photos, or both, with no hand marking. Mac only.

    python mac_cameras.py solve work/auto --video clip.mov --photos photos/     # either one alone works too
    python mac_cameras.py size  work/auto photos 4.20 "3:120,850 5:900,860" "3:2210,840 5:1980,870"

`solve` places the frames with the photogrammetry built into macOS, then refines every camera and lens against details
matched across the images. It writes one solution per lens, all in the same space: video.json with frames in video/,
photos.json with frames in photos/ (photos-2 and so on when the photos differ in shape or lens). kit.py, measure.py
and compare.py take them like any solution.json. Nothing has a real size until `size` is given one measured distance:
the two ends of it, each marked in two or more images as frame:x,y.

Needs macOS 14, Xcode or its command line tools, ffmpeg, numpy, scipy, pillow and opencv-python-headless.
"""
import argparse, glob, json, math, os, platform, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial.transform import Rotation
import frames as fr, scan
from solve_scene import project

MARK = '.made_by_mac_cameras'
HERE = os.path.dirname(os.path.abspath(__file__)); PHOTO = ('.heic', '.heif', '.jpg', '.jpeg', '.png')
FALLBACK = 'Mark points and solve by hand instead (SKILL.md, steps 2 and 3).'
SIDE, MOST = 1600, 3000                                                           # image size for matching, details per image
STEADIED, STILL = [.02, .01], [1e-6, 1e-6]                                         # how far stabilization moves the lens centre (in focal lengths) and zooms, frame to frame


# ------------------------------------------------------------------ getting the images ready
def helper(out):
    exe, src = os.path.join(out, '.mac_cameras'), os.path.join(HERE, 'mac_cameras.swift')
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        tmp = os.path.join(out, '.build'); os.makedirs(tmp, exist_ok=True); shutil.copy(src, os.path.join(tmp, 'main.swift'))    # top-level code has to be in main.swift
        r = subprocess.run(['xcrun', 'swiftc', '-O', os.path.join(tmp, 'main.swift'), '-o', exe], capture_output=True, text=True); shutil.rmtree(tmp)
        if r.returncode: sys.exit('could not build the Mac helper. Install the command line tools with: xcode-select --install\n' + r.stderr[-600:])
    return exe


def claim(a):
    """Make sure the output folder is ours to clear before clearing it: new, empty, or made by this script."""
    out = os.path.realpath(a.out); mark = os.path.join(out, MARK)
    for p in (a.video, a.photos):
        if not p: continue
        if not os.path.exists(p): sys.exit(f'{p} not found')
        if os.path.commonpath([out, os.path.realpath(p)]) == out: sys.exit(f'{p} is inside {a.out}, which this script clears. Give an output folder of its own, such as work/auto.')
    if a.photos and not [p for p in glob.glob(os.path.join(glob.escape(a.photos), '*')) if p.lower().endswith(PHOTO)]: sys.exit(f'no photos in {a.photos}')
    if os.path.isdir(out) and os.listdir(out) and not os.path.exists(mark): sys.exit(f'{a.out} already has files this script did not make. Give a new or empty folder.')
    os.makedirs(out, exist_ok=True); made = scan.load(mark) if os.path.exists(mark) else []
    for f in made + ['.all', '.build', '.mesh', '.photos', 'mesh', 'scan', 'mesh.ply', 'poses.json', 'solve.json', 'solve.npz']:           # so a failed run cannot pass off old results
        p = os.path.join(out, f); shutil.rmtree(p) if os.path.isdir(p) else os.path.exists(p) and os.remove(p)
    scan.save(mark, [])


def lens_px(f35, w, h): return f35 / 34.6 * max(w, h)                              # a 35 mm equivalent compares diagonals, and a phone sensor is 4:3


def video_lens(path):
    """35 mm equivalent the phone wrote into the clip, or None."""
    j = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', path], capture_output=True, text=True, check=True).stdout)
    for tags in [j['format'].get('tags', {})] + [s.get('tags', {}) for s in j['streams']]:
        for k, v in tags.items():
            if 'focal_length.35mm' in k.lower():
                try: return float(v)
                except ValueError: pass
    return None


def gather(a):
    """Images in out/<set>/f_NNN.jpg and a list of sets: name, files, size, starting focal length and how far to trust it."""
    from PIL import Image
    sets = []

    def folder(name):
        mark = os.path.join(a.out, MARK); scan.save(mark, scan.load(mark) + [name, name + '.json']); return os.path.join(a.out, name)
    if a.video:
        d = folder('video'); fr.extract(argparse.Namespace(video=a.video, dir=d, fps=a.fps)); names = sorted(fr.frame_files(d), key=lambda f: int(f[2:-4]))
        f35 = video_lens(a.video)
        with Image.open(os.path.join(d, names[0])) as im: w, h = im.size
        sets.append({'name': 'video', 'files': names, 'size': [w, h], 'f': 1.05 * lens_px(f35 or 26, w, h), 'trust': .1 if f35 else .25, 'loose': STEADIED, 'fps': a.fps})      # stabilization crops a little
    if a.photos:
        src = sorted(p for p in glob.glob(os.path.join(glob.escape(a.photos), '*')) if p.lower().endswith(PHOTO))
        tmp = os.path.join(a.out, '.photos'); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); order = os.path.join(tmp, 'list.txt')
        with open(order, 'w', encoding='utf-8') as f: f.writelines(f'{os.path.abspath(p)}\t{i:04d}.jpg\n' for i, p in enumerate(src))
        if subprocess.run([helper(a.out), 'prepare', order, tmp]).returncode: sys.exit('could not read the photos')
        info = scan.load(os.path.join(tmp, 'photos_info.json')); kinds = {}
        for i, p in enumerate(src): q = info[f'{i:04d}.jpg']; kinds.setdefault((q['w'], q['h'], round(q['f35'])), []).append(i)
        for n, ((w, h, f35), ids) in enumerate(sorted(kinds.items(), key=lambda kv: -len(kv[1]))):
            name = 'photos' if n == 0 else f'photos-{n + 1}'; d = folder(name); os.makedirs(d); files = [f'f_{k + 1:03d}.jpg' for k in range(len(ids))]
            for i, f in zip(ids, files): os.replace(os.path.join(tmp, f'{i:04d}.jpg'), os.path.join(d, f))
            sets.append({'name': name, 'files': files, 'size': [w, h], 'f': lens_px(f35 or 26, w, h), 'trust': .05 if f35 else .25, 'loose': STILL, 'from': [os.path.basename(src[i]) for i in ids]})
        shutil.rmtree(tmp)
    return sets


def apple(a, sets, tell=True, order='unordered'):
    """One run of Apple's photogrammetry over all images -> {image: (R, position)}, and its mesh in out/mesh."""
    from PIL import Image
    d = os.path.join(a.out, '.all'); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); shutil.rmtree(os.path.join(a.out, 'mesh'), ignore_errors=True); keys = {}; n = 0
    for s in sets:
        for f in s['files']:
            e = Image.Exif(); f35 = s['f'] / max(s['size']) * 34.6; x = e.get_ifd(0x8769); x[0x920A], x[0xA405] = f35 / 43.27 * 8, round(f35); e[0x10F], e[0x110] = 'Apple', 'iPhone'
            name = f'{n:05d}.jpg'; keys[name] = n; n += 1
            with Image.open(os.path.join(a.out, s['name'], f)) as im: im.save(os.path.join(d, name), quality=95, **({'exif': e} if tell else {}))
    r = subprocess.run([helper(a.out), 'solve', d, a.out, order], capture_output=True, text=True); shutil.rmtree(d)
    if r.returncode: return {}, (r.stderr.strip().splitlines() or ['photogrammetry failed'])[-1]
    path = os.path.join(a.out, 'poses.json')
    if not os.path.exists(path): return {}, 'photogrammetry gave no cameras'
    poses = scan.load(path); os.remove(path)
    return {keys[k]: (np.diag([1.0, -1, -1]) @ Rotation.from_quat(q[3:]).as_matrix().T, np.array(q[:3], float)) for k, q in poses.items()}, ''


def first_guess(a, sets):
    """Apple's cameras. It does best when told the lens, but a wrong lens is worse than none, so try other ways when few images are placed."""
    n = sum(len(s['files']) for s in sets); best, why = apple(a, sets); mesh, keep = os.path.join(a.out, 'mesh'), os.path.join(a.out, '.mesh')
    tries = ([(True, 'sequential')] if len(sets) == 1 and sets[0]['name'] == 'video' else []) + ([(False, 'sequential' if len(sets) == 1 else 'unordered')] if any(s['trust'] > .2 for s in sets) else [])
    for tell, order in tries:
        if len(best) >= .9 * n: break
        shutil.rmtree(keep, ignore_errors=True)
        if os.path.isdir(mesh): os.replace(mesh, keep)
        now, _ = apple(a, sets, tell, order)
        if len(now) > len(best): best = now
        else:
            shutil.rmtree(mesh, ignore_errors=True)
            if os.path.isdir(keep): os.replace(keep, mesh)
    shutil.rmtree(keep, ignore_errors=True)
    if len(best) < 5: sys.exit((why or f'only {len(best)} of {n} images could be placed') + '\nPlain walls, fast motion and too little overlap do this. ' + FALLBACK)
    return best


# ------------------------------------------------------------------ matching details
def details(path, size):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE); k = min(1, SIDE / max(size)); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
    kp, D = cv2.SIFT_create(MOST, contrastThreshold=.015).detectAndCompute(im, None)
    if D is None or len(kp) < 8: return np.zeros((0, 2)), np.zeros((0, 128), 'f')
    D = np.sqrt(D / (D.sum(1, keepdims=True) + 1e-9)); return (np.array([p.pt for p in kp]) + .5) / k, D.astype('f')


def pairs_to_try(cams, setof, near=14):
    """Neighbours in time, plus the images that look the same way from close by, some of them from the other sets."""
    n = len(setof); out = {(i, j) for i in range(n) for g in (1, 2, 4) if (j := i + g) < n and setof[i] == setof[j]}; ids = sorted(cams)
    P = np.array([cams[i][1] for i in ids]); F = np.array([cams[i][0][2] for i in ids]); S = np.array([setof[i] for i in ids]); size = np.median(np.linalg.norm(P - np.median(P, 0), axis=1)) + 1e-9
    for a, i in enumerate(ids):
        turn = np.degrees(np.arccos(np.clip(F @ F[a], -1, 1))); cost = np.linalg.norm(P - P[a], axis=1) / size + turn / 25; cost[a] = np.inf; cost[turn > 70] = np.inf
        for pool in (np.ones(len(ids), bool), S != S[a]):
            c = np.where(pool, cost, np.inf)
            for b in np.argsort(c)[:near if pool.all() else near // 2]:
                if np.isfinite(c[b]): out.add((min(i, ids[b]), max(i, ids[b])))
    return sorted(out)


def across(found, n, tried, most=1500):
    """Pairs between groups of images that nothing links yet, for a clip with a cut or a place filmed twice."""
    if not found: return []
    i, j = np.array(list(found)).T; lab = csgraph.connected_components(sparse.coo_matrix((np.ones(len(i)), (i, j)), (n, n)), directed=False)[1]
    p = [(a, b) for a in range(n) for b in range(a + 1, n) if lab[a] != lab[b] and (a, b) not in tried]; return p[::max(1, -(-len(p) // most))]


def match(A, B):
    """Mutual best matches that beat the runner-up, checked for one rigid camera move."""
    import cv2
    (pa, da), (pb, db) = A, B
    if len(pa) < 20 or len(pb) < 20: return np.zeros((0, 2), int)
    S = da @ db.T; r = np.arange(len(S)); j = S.argmax(1); best = S[r, j]; S[r, j] = -1; second = S.max(1); S[r, j] = best
    ok = (S.argmax(0)[j] == r) & (np.sqrt(np.maximum(2 - 2 * best, 0)) < .85 * np.sqrt(np.maximum(2 - 2 * second, 1e-9))); m = np.stack([r[ok], j[ok]], 1)
    if len(m) < 16: return np.zeros((0, 2), int)
    tol = 2.0 * max(1, np.ptp(pa, 0).max() / SIDE); cv2.setRNGSeed(0); F, keep = cv2.findFundamentalMat(pa[m[:, 0]], pb[m[:, 1]], cv2.USAC_MAGSAC, tol, .999, 2000)
    return m[keep.ravel() > 0] if F is not None and keep is not None and keep.sum() >= 16 else np.zeros((0, 2), int)


def tracks(feats, matches):
    """Join pairwise matches into one point per real detail. A track with two spots in one image is wrong, so it goes."""
    start = np.cumsum([0] + [len(f[0]) for f in feats]); I = np.concatenate([start[i] + m[:, 0] for (i, j), m in matches.items()]); J = np.concatenate([start[j] + m[:, 1] for (i, j), m in matches.items()])
    _, lab = csgraph.connected_components(sparse.coo_matrix((np.ones(len(I)), (I, J)), (start[-1],) * 2), directed=False)
    used = np.unique(np.r_[I, J]); im = np.searchsorted(start, used, 'right') - 1; t = np.unique(lab[used], return_inverse=True)[1]; n = t.max() + 1
    twice = np.unique(np.stack([t, im], 1), axis=0, return_counts=True); bad = np.zeros(n, bool); bad[twice[0][twice[1] > 1, 0]] = True
    keep = ~bad[t]; xy = np.concatenate([f[0] for f in feats])[used]; return im[keep], np.unique(t[keep], return_inverse=True)[1], xy[keep]


# ------------------------------------------------------------------ refining
class Refine:
    """Bundle adjustment: every camera, every point, one focal length and distortion per set, and a small shift and zoom
    per image, because stabilization crops each video frame in a different place."""

    def __init__(self, sets, setof, cams, obs):
        self.sets, self.setof = sets, np.array(setof); self.im, self.pt, self.xy = obs; self.R, self.C = np.tile(np.eye(3), (len(setof), 1, 1)), np.zeros((len(setof), 3)); self.on = np.zeros(len(setof), bool)
        for i, (R, c) in cams.items(): self.R[i], self.C[i], self.on[i] = R, c, True
        self.f0 = np.array([s['f'] for s in sets], float); self.f, self.k = self.f0.copy(), np.zeros(len(sets)); self.trust = np.array([s['trust'] for s in sets]); self.mid = np.array([s['size'] for s in sets], float) / 2
        self.unit = np.array([max(1, max(s['size']) / SIDE) for s in sets]); self.X = np.full((self.pt.max() + 1, 3), np.nan); self.w = np.zeros((len(setof), 3)); self.sw = np.array([[s['loose'][0]] * 2 + [s['loose'][1]] for s in sets])[self.setof]; self.good = np.ones(len(self.im), bool)

    def error(self, sel):
        """Miss in pixels at matching size, and depth."""
        i, g = self.im[sel], self.setof[self.im[sel]]; x = np.einsum('nij,nj->ni', self.R[i], self.X[self.pt[sel]] - self.C[i]); z = np.where(np.abs(x[:, 2]) < 1e-9, 1e-9, x[:, 2]); uv = x[:, :2] / z[:, None]; r2 = (uv ** 2).sum(1)
        return (self.f[g, None] * (uv * ((1 + self.k[g] * r2) * (1 + self.w[i, 2]))[:, None] + self.w[i, :2]) + self.mid[g] - self.xy[sel]) / self.unit[g, None], x, uv, r2

    def rays(self, sel):
        i, g = self.im[sel], self.setof[self.im[sel]]; u = ((self.xy[sel] - self.mid[g]) / self.f[g, None] - self.w[i, :2]) / (1 + self.w[i, 2:]); a = u.copy()
        for _ in range(6): a = u / (1 + self.k[g] * (a ** 2).sum(1))[:, None]
        d = np.einsum('nji,nj->ni', self.R[i], np.c_[a, np.ones(len(a))]); return d / np.linalg.norm(d, axis=1, keepdims=True)

    def place(self, tol):
        """Triangulate every point from the cameras as they are, then keep the marks that agree."""
        sel = np.flatnonzero(self.on[self.im]); n = len(self.X); w = np.ones(len(sel)); d = self.rays(sel); o = self.C[self.im[sel]]; M = np.eye(3) - d[:, :, None] * d[:, None, :]
        for _ in range(5):
            A, b = np.zeros((n, 3, 3)), np.zeros((n, 3)); np.add.at(A, self.pt[sel], w[:, None, None] * M); np.add.at(b, self.pt[sel], w[:, None] * np.einsum('nij,nj->ni', M, o))
            self.X = np.linalg.solve(A + 1e-9 * np.eye(3), b[..., None])[..., 0]; e, x, *_ = self.error(sel); e = np.linalg.norm(e, axis=1); w = np.where(x[:, 2] > 0, 1 / (1 + (e / tol) ** 2), 1e-4)
        self.good[:] = False; self.good[sel] = (e < 3 * tol) & (x[:, 2] > 0); self.prune()

    def prune(self, least=1.5):
        """Drop points seen fewer than twice, or only along nearly parallel lines of sight."""
        sel = np.flatnonzero(self.good); d = self.rays(sel); n = len(self.X); count = np.bincount(self.pt[sel], minlength=n); mean = np.zeros((n, 3)); np.add.at(mean, self.pt[sel], d); mean /= np.linalg.norm(mean, axis=1, keepdims=True) + 1e-12
        off = np.zeros(n); np.maximum.at(off, self.pt[sel], np.degrees(np.arccos(np.clip((d * mean[self.pt[sel]]).sum(1), -1, 1)))); keep = (count >= 2) & (off * 2 > least); self.good &= keep[self.pt]

    def adjust(self, tol, rounds, lens=True):
        lam = 1e-4; last = None
        for _ in range(rounds):
            sel = np.flatnonzero(self.good); ids, ci = np.unique(self.im[sel], return_inverse=True); pts, pi = np.unique(self.pt[sel], return_inverse=True); g = self.setof[self.im[sel]]; m, nc, G = len(sel), len(ids), len(self.sets)
            def cost():
                e, x, *_ = self.error(sel); s = (e ** 2).sum(1) / tol ** 2; return tol ** 2 * np.log1p(s).sum() + (((self.f / self.f0 - 1) / self.trust) ** 2).sum() + ((self.k / .05) ** 2).sum() + ((self.w[ids] / self.sw[ids]) ** 2).sum() + 1e6 * (x[:, 2] <= 0).sum()
            e, x, uv, r2 = self.error(sel); w = 1 / np.sqrt(1 + (e ** 2).sum(1) / tol ** 2); last = cost() if last is None else last
            f, k, z = self.f[g], self.k[g], x[:, 2]; v = self.w[self.im[sel]]; Jd = (f * (1 + v[:, 2]))[:, None, None] * ((1 + k * r2)[:, None, None] * np.eye(2) + 2 * k[:, None, None] * uv[:, :, None] * uv[:, None, :]) / self.unit[g, None, None]
            Jx = Jd @ (np.concatenate([np.tile(np.eye(2), (m, 1, 1)), -uv[:, :, None]], 2) / z[:, None, None]); R = self.R[self.im[sel]]
            cross = np.zeros((m, 3, 3)); cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 0], cross[:, 1, 2], cross[:, 2, 0], cross[:, 2, 1] = x[:, 2], -x[:, 1], -x[:, 2], x[:, 0], x[:, 1], -x[:, 0]      # d(turned x) / d(turn)
            Jp = Jx @ R * w[:, None, None]; u = uv / self.unit[g, None]; full = u * ((1 + k * r2) * f)[:, None]; Jl = np.stack([full * (1 + v[:, 2:]) + (f / self.unit[g])[:, None] * v[:, :2], (f * r2 * (1 + v[:, 2]))[:, None] * u], 2) * lens
            Jw = np.concatenate([(f / self.unit[g])[:, None, None] * np.eye(2), full[:, :, None]], 2) * lens
            Jc = np.concatenate([Jx @ cross, -Jx @ R, Jw, Jl], 2) * w[:, None, None]; e = e * w[:, None]
            col = np.concatenate([9 * ci[:, None] + np.arange(9), 9 * nc + 2 * g[:, None] + np.arange(2)], 1); P = 9 * nc + 2 * G; row = np.repeat(np.arange(2 * m), 11).reshape(m, 2, 11)
            A = sparse.csr_matrix((Jc.ravel(), (row.ravel(), np.repeat(col[:, None], 2, 1).ravel())), (2 * m, P)); B = sparse.csr_matrix((Jp.ravel(), (np.repeat(np.arange(2 * m), 3), np.repeat((3 * pi[:, None] + np.arange(3))[:, None], 2, 1).ravel())), (2 * m, 3 * len(pts)))
            U, ga, gb = (A.T @ A).toarray(), A.T @ e.ravel(), B.T @ e.ravel(); W = (A.T @ B).tocsr(); V = np.zeros((len(pts), 3, 3)); np.add.at(V, pi, Jp.transpose(0, 2, 1) @ Jp)
            q = (9 * np.arange(nc)[:, None] + np.arange(6, 9)).ravel(); U[q, q] += 1 / self.sw[ids].ravel() ** 2; ga[q] += (self.w[ids] / self.sw[ids] ** 2).ravel(); q = 9 * nc + np.arange(G) * 2; U[q, q] += 1 / self.trust ** 2; ga[q] += (self.f / self.f0 - 1) / self.trust ** 2; U[q + 1, q + 1] += 1 / .05 ** 2; ga[q + 1] += self.k / .05 ** 2
            before = self.R.copy(), self.C.copy(), self.X.copy(), self.f.copy(), self.k.copy(), self.w.copy()
            for _ in range(6):
                dV = V + lam * np.einsum('nii->n', V)[:, None, None] * np.eye(3) + 1e-12 * np.eye(3); Vi = np.linalg.inv(dV); Vs = sparse.bsr_matrix((Vi, np.arange(len(pts)), np.arange(len(pts) + 1)), (3 * len(pts),) * 2).tocsr()
                WV = W @ Vs; S = U + np.diag(lam * np.diag(U) + 1e-9) - (WV @ W.T).toarray(); dc = -np.linalg.solve(S, ga - WV @ gb); dp = -(Vs @ (gb + W.T @ dc)).reshape(-1, 3); c = dc[:9 * nc].reshape(-1, 9); L = dc[9 * nc:].reshape(-1, 2)
                self.R[ids] = Rotation.from_rotvec(c[:, :3]).as_matrix() @ self.R[ids]; self.C[ids] += c[:, 3:6]; self.X[pts] += dp
                if lens: self.w[ids] += c[:, 6:]; self.f = np.maximum(self.f * (1 + L[:, 0]), .3 * self.f0); self.k = np.clip(self.k + L[:, 1], -.4, .4)
                now = cost()
                if now < last: lam = max(lam / 5, 1e-9); break
                self.R, self.C, self.X, self.f, self.k, self.w = (v.copy() for v in before); lam *= 8
            else: return
            done = last - now < 1e-5 * last; last = now
            if done: return

    def enrol(self):
        """Cameras Apple left out, placed from points that are already solved."""
        have = np.zeros(len(self.X), bool); have[self.pt[self.good]] = True; new = 0
        for i in np.flatnonzero(~self.on):
            s = np.flatnonzero((self.im == i) & have[self.pt]); g = self.setof[i]
            if len(s) < 25: continue
            import cv2
            K = np.array([[self.f[g], 0, self.mid[g, 0]], [0, self.f[g], self.mid[g, 1]], [0, 0, 1]]); ok, r, t, inl = cv2.solvePnPRansac(self.X[self.pt[s]], self.xy[s], K, np.array([self.k[g], 0, 0, 0]), reprojectionError=6 * self.unit[g], iterationsCount=2000, confidence=.999)
            if ok and inl is not None and len(inl) >= max(20, .4 * len(s)): R = cv2.Rodrigues(r)[0]; self.R[i], self.C[i], self.on[i] = R, -R.T @ t.ravel(), True; new += 1
        return new

    def drop_loose(self, least=20):
        n = np.bincount(self.im[self.good], minlength=len(self.on)); self.on &= n >= least; self.good &= self.on[self.im]; self.prune()

    def run(self):
        self.place(20); start = self.good.sum() / max(1, self.on[self.im].sum())
        if start < .15: sys.exit(f'only {start:.0%} of the matched details agree with the first cameras, so they cannot be trusted. ' + FALLBACK)
        self.adjust(10, 8, lens=False); self.place(10); self.adjust(6, 12); self.place(5)
        for _ in range(12):                                                       # each new camera can bring its neighbours in
            if not self.enrol(): break
            self.place(5); self.adjust(5, 4)
        for tol in (3, 1.5): self.adjust(tol, 15); self.place(tol); self.drop_loose()
        self.adjust(1, 25)
        for _ in range(3):                                                        # a camera held by almost nothing is worse than none
            before = self.on.sum(); self.place(1.5); self.drop_loose(); self.adjust(1, 10)
            if self.on.sum() == before: break


def one_piece(im, pt, n):
    """The largest group of images that share points with each other."""
    _, lab = csgraph.connected_components(sparse.coo_matrix((np.ones(len(im)), (im, n + pt)), (n + pt.max() + 1,) * 2), directed=False); lab = lab[:n]; return lab == np.bincount(lab[np.unique(im)]).argmax()


# ------------------------------------------------------------------ writing it out
def recentre(path, f, w):
    """Undo one frame's own shift and zoom, so a single lens fits the whole set. Edges are stretched over the thin gap."""
    import cv2
    im = cv2.imread(path); mid = np.array(im.shape[1::-1]) / 2 - .5; z = 1 + w[2]
    if max(abs(f * w[:2]).max(), abs(w[2]) * mid.max()) < .5: return
    M = np.c_[z * np.eye(2), mid + f * w[:2] - z * mid]                          # where each new pixel comes from
    cv2.imwrite(path, cv2.warpAffine(im, M, im.shape[1::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), [cv2.IMWRITE_JPEG_QUALITY, 95])


def upright(R):
    """People hold a phone level, so the direction every picture's sideways axis avoids is up."""
    up = np.linalg.eigh(np.einsum('ni,nj->ij', R[:, 0], R[:, 0]))[1][:, 0]; up = up if (R[:, 1] @ up).mean() < 0 else -up; return scan.turn(up, np.array([0, 0, 1.0]))


def finish(out):
    """solve.npz -> scan/, and one solution per set, about the right size but not to scale yet."""
    st = scan.load(os.path.join(out, 'solve.json')); z = np.load(os.path.join(out, 'solve.npz')); folder = os.path.join(out, 'scan'); A, t, info, P = None, None, None, None
    if os.path.exists(os.path.join(out, 'mesh.ply')):
        try: scan.main(['prepare', os.path.join(out, 'mesh.ply'), folder, '--kind', 'photo', '--up', 'z']); info, P, _ = scan.load_scan(folder); A, t = np.array(info['A']), np.array(info['t']); shutil.copy(os.path.join(folder, 'mesh.ply'), os.path.join(folder, 'aligned.ply')); np.savez_compressed(os.path.join(folder, 'aligned.npz'), P=P.astype(np.float32))
        except SystemExit as e: print('the rough mesh gave no surfaces:', e)
    if info is None:
        k = 8 / max(np.ptp(np.percentile(z['X'], [2, 98], 0), axis=0).max(), 1e-9); A = k * np.eye(3); t = -k * np.r_[np.median(z['X'][:, :2], 0), np.percentile(z['X'][:, 2], 1)]; print('NO SURFACES: height 0 is only the lowest detail seen, and walls have to be measured from the images')
    surf, points = scan.solution_surfaces(info, P) if info else ({'ground': dict(scan.GROUND)}, {}); Rl = A / np.linalg.norm(A[:, 0])
    for n, q in enumerate(st['sets']):
        cams = {}
        for i in np.flatnonzero((z['setof'] == n) & z['on']):
            c = scan.camera_entry(z['R'][i] @ Rl.T, A @ z['C'][i] + t); c.update(n_marks=int(z['marks'][i]), median_px=round(float(z['miss'][i]), 2)); cams[str(int(z['number'][i]))] = c
        sol = {'image_size': q['size'], 'extract_fps': q.get('fps'), 'f': float(z['f'][n]), 'k1': float(z['k'][n]), 'surfaces': surf, 'points': points, 'stderr': {}, 'cameras': cams, 'grids': [], 'median_px': float(np.median([c['median_px'] for c in cams.values()])) if cams else None, 'to_scale': False, 'source': 'mac_cameras.py'}
        if 'from' in q: sol['photo_files'] = {str(k + 1): f for k, f in enumerate(q['from'])}
        path = os.path.join(out, q['name'] + '.json')
        if cams: scan.save(path, sol); print(f"{q['name']}: {len(cams)}/{len(q['files'])} placed, details miss by {sol['median_px']:.1f}px, focal {sol['f']:.0f}px of {max(q['size'])}, k1 {sol['k1']:+.3f}. wrote {path}")
        else: print(f"{q['name']}: NONE placed")
        if len(cams) < .8 * len(q['files']): print('  many are missing. More overlap and slower movement help. ' + FALLBACK)
    print('SCALE IS A GUESS: measure one long distance on site and run mac_cameras.py size.')


def solve(a):
    if platform.system() != 'Darwin': sys.exit('this uses the photogrammetry built into macOS. On Windows use realityscan.py. ' + FALLBACK)
    if not a.video and not a.photos: sys.exit('give --video, --photos or both')
    try: import cv2                                                                # noqa: F401
    except ImportError: sys.exit('install opencv-python-headless into .venv first')
    claim(a)
    sets = gather(a); setof = [n for n, s in enumerate(sets) for _ in s['files']]; paths = [os.path.join(a.out, s['name'], f) for s in sets for f in s['files']]
    if len(paths) < 5: sys.exit('too few images: give at least 5 that overlap')
    print(f'{len(paths)} images: ' + ', '.join(f"{len(s['files'])} {s['name']}" for s in sets) + '. Placing them...', flush=True); cams = first_guess(a, sets)
    print(f'first pass placed {len(cams)}. Refining...', flush=True); 
    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        feats = list(pool.map(lambda q: details(q[0], sets[q[1]]['size']), zip(paths, setof))); look = lambda tries: {p: m for p, m in zip(tries, pool.map(lambda p: match(feats[p[0]], feats[p[1]]), tries)) if len(m)}
        tries = pairs_to_try(cams, setof); found = look(tries); far = across(found, len(setof), set(tries)); found.update(look(far))
    if not found: sys.exit('no details match between the images. ' + FALLBACK)
    first = {i: c.copy() for i, (_, c) in cams.items()}; turns = {i: R.copy() for i, (R, _) in cams.items()}; b = Refine(sets, setof, cams, tracks(feats, found)); b.run()
    keep = one_piece(b.im[b.good], b.pt[b.good], len(setof)); b.on &= keep; b.good &= b.on[b.im]
    if b.on.sum() < 5: sys.exit('fewer than 5 cameras hold together. ' + FALLBACK)
    up = upright(b.R[b.on]); used = np.unique(b.pt[b.good]); e = np.linalg.norm(b.error(np.arange(len(b.im)))[0], axis=1); marks = np.bincount(b.im[b.good], minlength=len(setof))
    miss = [float(np.median(e[b.good & (b.im == i)])) * b.unit[setof[i]] if marks[i] else np.nan for i in range(len(setof))]; number = [int(f[2:-4]) for s in sets for f in s['files']]
    ids = [i for i in first if b.on[i]]; k, R, t = scan.umeyama(np.array([first[i] for i in ids]), b.C[ids])                          # Apple's space -> the refined one
    Q = sum(b.R[i].T @ turns[i] for i in ids); U, _, Vt = np.linalg.svd(Q); R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt; t = b.C[ids].mean(0) - k * R @ np.mean([first[i] for i in ids], 0)   # directions fix the turn better than positions on one path
    obj = glob.glob(os.path.join(a.out, 'mesh', '*.obj'))
    if obj: V, F, _ = scan.read(obj[0]); scan.write_ply(os.path.join(a.out, 'mesh.ply'), (k * V.astype(float) @ R.T + t) @ up.T, F)
    else: print('Apple made no mesh, so there are cameras but no surfaces')
    for i in np.flatnonzero(b.on): recentre(paths[i], b.f[setof[i]], b.w[i])
    np.savez_compressed(os.path.join(a.out, 'solve.npz'), R=b.R @ up.T, C=b.C @ up.T, X=b.X[used] @ up.T, on=b.on, f=b.f, k=b.k, setof=b.setof, number=number, marks=marks, miss=miss); scan.save(os.path.join(a.out, 'solve.json'), {'sets': sets}); finish(a.out)


def size(a):
    """Set the real size from one measured distance."""
    from measure import Scene
    path = os.path.join(a.out, a.set + '.json')
    if not os.path.exists(path): sys.exit(f'{path} not found: run solve first')
    s = Scene(path); ends, worst, narrow = [], 0, 180
    for name, text in (('one end', a.a), ('other end', a.b)):
        obs = {int(q.split(':')[0]): tuple(float(v) for v in q.split(':')[1].split(',')) for q in text.split()}; lost = [f for f in obs if f not in s.cam]
        if lost: sys.exit(f'{a.set} {lost[0]} has no camera. Placed: ' + ', '.join(map(str, sorted(s.cam))))
        if len(obs) < 2: sys.exit(f'mark {name} in two or more images')
        X = s.tri(name, obs); ends.append(X); d = np.array([s.ray(f, p)[1] for f, p in obs.items()]); narrow = min(narrow, np.degrees(np.arccos(np.clip((d @ d.T).min(), -1, 1)))); worst = max([worst] + [np.linalg.norm(s.px(f, X) - np.array(p)) for f, p in obs.items()])
    now = float(np.linalg.norm(ends[0] - ends[1])); print(f'that distance was {now:.3f}, now {a.metres:.3f} m')
    if worst > .01 * max(s.size): print(f'CHECK THE MARKS: one misses by {worst:.0f}px, so the ends may not be the same spot in every image')
    if narrow < 15: print(f'WEAK SIZE: one end is seen from only {narrow:.0f} degrees apart, which can put every size out by a percent or more. Add images of both ends taken from further apart, or use another length.')
    k = a.metres / now; folder = os.path.join(a.out, 'scan')
    for q in scan.load(os.path.join(a.out, 'solve.json'))['sets']:                                                  # all sets share one space, so they all grow together
        path = os.path.join(a.out, q['name'] + '.json')
        if not os.path.exists(path): continue
        sol = scan.load(path); sol['to_scale'] = True; mul = lambda v: (np.array(v, float) * k).tolist(); sol['points'] = {n: mul(p) for n, p in sol['points'].items()}
        for c in sol['cameras'].values(): c['pos'] = mul(c['pos'])
        for p in sol['surfaces'].values(): p.update(d=p['d'] * k, origin=mul(p['origin']))
        scan.save(path, sol); print('sized', path)
    if os.path.exists(os.path.join(folder, 'scan.json')):
        scan.rescale(folder, k); shutil.copy(os.path.join(folder, 'mesh.ply'), os.path.join(folder, 'aligned.ply'))
        with np.load(os.path.join(folder, 'cloud.npz')) as z: P = z['P']
        np.savez_compressed(os.path.join(folder, 'aligned.npz'), P=P)
    print('Check a second length you know before trusting the rest.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0]); s = p.add_subparsers(dest='cmd', required=True)
    e = s.add_parser('solve'); e.add_argument('out'); e.add_argument('--video'); e.add_argument('--photos', help='folder of photos'); e.add_argument('--fps', type=float, default=3, help='video frames per second to use'); e.set_defaults(run=solve)
    e = s.add_parser('size'); e.add_argument('out'); e.add_argument('set', help='which images the marks are in: photos, video, photos-2'); e.add_argument('metres', type=float); e.add_argument('a', help='one end, as "frame:x,y frame:x,y"'); e.add_argument('b', help='the other end'); e.set_defaults(run=size)
    a = p.parse_args(argv); a.run(a)


if __name__ == '__main__':
    main()
