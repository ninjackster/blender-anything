"""mac_cameras.py on made-up cameras and details, whose answer is known. No Mac, Blender or phone clip needed."""
import contextlib, io, os, shutil, sys, tempfile, unittest
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'skills', 'blender-anything', 'scripts')]
import mac_cameras as mc
import scan
from measure import Scene
from solve_scene import cam_R, project
try: import cv2
except ImportError: cv2 = None


def world(seed=0, shift=.012, noise=.4):
    """A walk past a 6 x 4 m room corner: 24 video frames with a moving crop, then 8 photos with another lens."""
    rng = np.random.default_rng(seed); X = np.concatenate([np.c_[rng.uniform(0, 6, 250), np.full(250, 4.), rng.uniform(0, 2.6, 250)], np.c_[np.full(150, 6.), rng.uniform(0, 4, 150), rng.uniform(0, 2.6, 150)], np.c_[rng.uniform(0, 6, 200), rng.uniform(0, 4, 200), np.zeros(200)]])
    sets = [{'name': 'video', 'files': [f'f_{i + 1:03d}.jpg' for i in range(24)], 'size': [1080, 1920], 'f': 1400., 'trust': .25, 'loose': mc.STEADIED, 'fps': 3}, {'name': 'photos', 'files': [f'f_{i + 1:03d}.jpg' for i in range(8)], 'size': [3024, 4032], 'f': 3000., 'trust': .05, 'loose': mc.STILL, 'from': [f'IMG_{i}.HEIC' for i in range(8)]}]
    setof = [0] * 24 + [1] * 8; true_f = [1330., 3060.]; cams, W = [], np.zeros((32, 3)); im, pt, xy = [], [], []
    for i in range(32):
        t = i / 23 if i < 24 else (i - 24) / 7; C = np.array([.6 + 3.2 * t, .5 + .5 * np.sin(5 * t), 1.5 + .1 * np.sin(9 * t)]); R = cam_R([np.radians(75 - 40 * t), np.radians(-8), np.radians(2 * np.sin(7 * t))]); cams.append((R, C)); g = setof[i]
        if g == 0: W[i] = [*rng.uniform(-shift, shift, 2), rng.uniform(-.004, .004)]
        p = project(true_f[g], 0, sets[g]['size'], C, R, X); mid = np.array(sets[g]['size']) / 2; p = mid + (p - mid) * (1 + W[i, 2]) + true_f[g] * W[i, :2]
        ok = ((X - C) @ R[2] > .3) & (p > 0).all(1) & (p < sets[g]['size']).all(1); k = np.flatnonzero(ok); im += [i] * len(k); pt += list(k); xy.append(p[k] + rng.normal(0, noise * (1 if g == 0 else 2.5), (len(k), 2)))
    return X, sets, setof, cams, W, true_f, (np.array(im), np.array(pt), np.concatenate(xy))


def solved(seed=0, wrong=.03, lose=()):
    X, sets, setof, cams, W, f, (im, pt, xy) = world(seed); rng = np.random.default_rng(seed + 1)
    bad = rng.random(len(im)) < .05; xy = xy.copy(); xy[bad] += rng.normal(0, 200, (bad.sum(), 2))                                                          # one mark in twenty is nonsense
    start = {i: (mc.Rotation.from_rotvec(rng.normal(0, .02, 3)).as_matrix() @ R, C + rng.normal(0, wrong, 3)) for i, (R, C) in enumerate(cams) if i not in lose}
    b = mc.Refine(sets, setof, start, (im, pt, xy)); b.run(); return X, sets, setof, cams, W, f, b


class Refining(unittest.TestCase):
    def test_stays_put_once_solved(self):
        X, sets, setof, cams, W, f, b = solved(); before = b.f.copy(), b.C.copy(); e0 = np.linalg.norm(b.error(np.flatnonzero(b.good))[0], axis=1); b.adjust(1, 5); e1 = np.linalg.norm(b.error(np.flatnonzero(b.good))[0], axis=1)
        self.assertLessEqual(np.median(e1), np.median(e0) * 1.02); self.assertLess(np.abs(b.f / before[0] - 1).max(), .003)          # already at the bottom, so it stays

    def test_finds_cameras_and_lenses_despite_a_moving_crop(self):
        X, sets, setof, cams, W, f, b = solved(); self.assertTrue(b.on.all()); C = np.array([c for _, c in cams]); k, R, t = scan.umeyama(b.C, C); off = np.linalg.norm(k * b.C @ R.T + t - C, axis=1)
        self.assertLess(np.median(off), .02); self.assertLess(off.max(), .05); self.assertLess(np.abs(b.f / f - 1).max(), .015)

    def test_brings_in_a_camera_the_first_pass_left_out(self):
        if cv2 is None: self.skipTest('needs OpenCV')
        *_, b = solved(lose=(5, 6, 27)); self.assertTrue(b.on[[5, 6, 27]].all())

    def test_refuses_a_nonsense_start(self):
        X, sets, setof, cams, W, f, obs = world(); rng = np.random.default_rng(1); start = {i: (mc.Rotation.random(random_state=i).as_matrix(), rng.uniform(-5, 5, 3)) for i in range(32)}
        with self.assertRaises(SystemExit): mc.Refine(sets, setof, start, obs).run()


class Output(unittest.TestCase):
    def setUp(self): self.dir = tempfile.mkdtemp()

    def tearDown(self): shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, b, sets, setof):
        up = mc.upright(b.R[b.on]); n = np.bincount(b.im[b.good], minlength=len(setof)); used = np.unique(b.pt[b.good])
        np.savez_compressed(os.path.join(self.dir, 'solve.npz'), R=b.R @ up.T, C=b.C @ up.T, X=b.X[used] @ up.T, on=b.on, f=b.f, k=b.k, setof=b.setof, number=[int(f[2:-4]) for s in sets for f in s['files']], marks=n, miss=np.ones(len(setof))); scan.save(os.path.join(self.dir, 'solve.json'), {'sets': sets})
        with contextlib.redirect_stdout(io.StringIO()): mc.finish(self.dir)

    def test_one_measured_length_sizes_everything(self):
        X, sets, setof, cams, W, f, b = solved(); self.write(b, sets, setof); self.assertFalse(scan.load(os.path.join(self.dir, 'photos.json'))['to_scale'])
        see = lambda p: {i - 23: project(f[1], 0, sets[1]['size'], cams[i][1], cams[i][0], np.array(p))[0] for i in range(24, 32)}
        inside = lambda p: {k: v for k, v in see(p).items() if (v > 0).all() and (v < sets[1]['size']).all()}; text = lambda p: ' '.join(f'{k}:{v[0]:.0f},{v[1]:.0f}' for k, v in inside(p).items()); a, c, d = [2.2, 4, .4], [5.2, 4, 1.8], [6, 2.5, 1.0]
        for _ in range(2):                                                        # running it again must not change the size
            with contextlib.redirect_stdout(io.StringIO()): mc.main(['size', self.dir, 'photos', repr(float(np.linalg.norm(np.subtract(a, c)))), text(a), text(c)])
            s = Scene(os.path.join(self.dir, 'photos.json'))
            with contextlib.redirect_stdout(io.StringIO()): q = [s.tri('', inside(p)) for p in (a, c, d)]
            self.assertTrue(s.s['to_scale']); self.assertAlmostEqual(np.linalg.norm(q[0] - q[1]), np.linalg.norm(np.subtract(a, c)), delta=.01); self.assertAlmostEqual(np.linalg.norm(q[1] - q[2]), np.linalg.norm(np.subtract(c, d)), delta=.05)
        v = scan.load(os.path.join(self.dir, 'video.json'))['cameras']; w = scan.load(os.path.join(self.dir, 'photos.json'))['cameras']; self.assertAlmostEqual(np.linalg.norm(np.subtract(v['1']['pos'], w['8']['pos'])), np.linalg.norm(cams[0][1] - cams[31][1]), delta=.05)      # both sets stay in one space

    def test_warns_when_the_length_is_seen_from_one_side(self):
        X, sets, setof, cams, W, f, b = solved(); self.write(b, sets, setof); said = io.StringIO()
        text = lambda p: ' '.join('{}:{:.0f},{:.0f}'.format(i - 23, *project(f[1], 0, sets[1]['size'], cams[i][1], cams[i][0], np.array(p))[0]) for i in (24, 25))
        with contextlib.redirect_stdout(said): mc.main(['size', self.dir, 'photos', '2', text([2.2, 4, .4]), text([3.6, 4, 1.8])])
        self.assertIn('WEAK SIZE', said.getvalue())

    @unittest.skipIf(cv2 is None, 'needs OpenCV')
    def test_recentred_frame_fits_the_single_lens(self):
        """A dot drawn where the shifted, zoomed frame has it must land where project() says."""
        f, w, size = 900., np.array([.02, -.015, .01]), (720, 960); p = os.path.join(self.dir, 'x.jpg')
        for uv in ([0, 0], [.25, -.3], [-.3, .4]):
            want = np.array(size) / 2 + f * np.array(uv); at = np.array(size) / 2 + f * (np.array(uv) * (1 + w[2]) + w[:2]); y, x = np.mgrid[:size[1], :size[0]] + .5
            Image.fromarray((255 * np.exp(-((x - at[0]) ** 2 + (y - at[1]) ** 2) / 18)).astype('uint8')).convert('RGB').save(p, quality=98); mc.recentre(p, f, w); g = np.asarray(Image.open(p).convert('L'), float); g[g < 30] = 0
            np.testing.assert_allclose([(g * x).sum() / g.sum(), (g * y).sum() / g.sum()], want, atol=.2)


class Folders(unittest.TestCase):
    """The output folder gets cleared, so it must never be one that holds someone's own files."""
    def setUp(self): self.dir = tempfile.mkdtemp(); self.at = lambda *p: os.path.join(self.dir, *p); os.makedirs(self.at('mine', 'photos')); Image.new('RGB', (8, 8)).save(self.at('mine', 'photos', 'a.jpg'))

    def tearDown(self): shutil.rmtree(self.dir, ignore_errors=True)

    def claim(self, out, photos): mc.claim(mc.argparse.Namespace(out=out, video=None, photos=photos))

    def test_leaves_other_peoples_folders_alone(self):
        os.makedirs(self.at('src')); Image.new('RGB', (8, 8)).save(self.at('src', 'b.jpg'))
        for out, photos in ((self.at('mine'), self.at('mine', 'photos')), (self.at('mine'), self.at('src')), (self.at('new'), self.at('nowhere'))):
            with self.assertRaises(SystemExit): self.claim(out, photos)
        self.assertTrue(os.path.exists(self.at('mine', 'photos', 'a.jpg')))

    def test_clears_only_what_it_made(self):
        out = self.at('auto'); self.claim(out, self.at('mine', 'photos')); scan.save(os.path.join(out, mc.MARK), ['photos', 'photos.json']); os.makedirs(os.path.join(out, 'photos')); os.makedirs(os.path.join(out, 'scan')); os.makedirs(os.path.join(out, 'photos_originals'))
        self.claim(out, self.at('mine', 'photos')); self.assertEqual(sorted(os.listdir(out)), [mc.MARK, 'photos_originals'])


class Scaling(unittest.TestCase):
    def test_rescale_only_multiplies(self):
        with tempfile.TemporaryDirectory() as d:
            box = np.array([[x, y, z] for x in (0, 4.) for y in (0, 3.) for z in (0, 2.5)]); F = np.array([[0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5]]); scan.write_ply(os.path.join(d, 'm.ply'), box, F); s = os.path.join(d, 's')
            with contextlib.redirect_stdout(io.StringIO()): scan.main(['prepare', os.path.join(d, 'm.ply'), s, '--up', 'z', '--scale', '1', '--filler', '0'])
            a, P, _ = scan.load_scan(s); scan.rescale(s, 2.0); b, Q, _ = scan.load_scan(s); self.assertEqual(list(a['surfaces']), list(b['surfaces'])); np.testing.assert_allclose(Q, 2 * P, atol=1e-4)
            for n, q in a['surfaces'].items(): self.assertAlmostEqual(b['surfaces'][n]['d'], 2 * q['d'], places=3); np.testing.assert_allclose(b['surfaces'][n]['corners'], 2 * np.array(q['corners']), atol=1e-3)


class Details(unittest.TestCase):
    def test_a_track_with_two_spots_in_one_image_is_dropped(self):
        feats = [(np.arange(6).reshape(3, 2).astype(float), None)] * 3; im, pt, xy = mc.tracks(feats, {(0, 1): np.array([[0, 0], [1, 1]]), (1, 2): np.array([[0, 0], [1, 1]]), (0, 2): np.array([[2, 1]])})
        self.assertEqual(sorted(im.tolist()), [0, 1, 2]); self.assertEqual(set(pt.tolist()), {0})

    def test_unlinked_groups_get_compared(self):
        far = mc.across({(0, 1): 1, (2, 3): 1}, 4, {(1, 2)}); self.assertEqual(sorted(far), [(0, 2), (0, 3), (1, 3)]); self.assertEqual(mc.across({(0, 1): 1, (1, 2): 1}, 3, set()), [])


if __name__ == '__main__':
    unittest.main()
