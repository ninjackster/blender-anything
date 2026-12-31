"""fit_look.py, given frames made from the raw renders by a known exposure and haze, must find them again, past frame 999 too."""
import json, os, subprocess, sys, tempfile, unittest
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'skills', 'blender-anything', 'scripts', 'fit_look.py')


def film(d, f, raw, seen):
    """Save a raw render and the video frame a phone would have made of the light `seen`."""
    np.save(os.path.join(d, f'r_{f:03d}.npy'), raw.astype(np.float32))
    x = np.clip(seen, 0, 1); srgb = np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)
    Image.fromarray(np.round(srgb * 255).astype(np.uint8)).save(os.path.join(d, f'f_{f:03d}.jpg'), quality=100, subsampling=0)


def fit(d):
    out = os.path.join(d, 'look.json'); r = subprocess.run([sys.executable, SCRIPT, d, d, out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(out) as f: return json.load(f), r.stdout


class Look(unittest.TestCase):
    def test_exposure_of_each_frame(self):
        with tempfile.TemporaryDirectory() as d:
            stops = {7: -1.0, 999: 1.0, 1000: .5}; raw = np.full((32, 48, 3), .2)
            for f, e in stops.items(): film(d, f, raw, raw * 2 ** e)
            look, said = fit(d)
            self.assertEqual(sorted(look['exposure']), sorted(map(str, stops)))
            for f, e in stops.items(): self.assertAlmostEqual(look['exposure'][str(f)], e, delta=.02, msg=f'frame {f}')
            self.assertEqual((look['threshold'], look['clamp']), (6, 600))
            self.assertEqual([h['rgb'] for h in look['haze']], [[0, 0, 0]] * 4)
            self.assertIn('no haze was fitted', said)

    def test_haze_around_a_lamp(self):
        with tempfile.TemporaryDirectory() as d:
            raw = np.full((64, 64, 3), .1); raw[28:36, 28:36] = 40; lamp = raw * (raw > 6); k = [.2, .1, .05]
            halo = np.stack([gaussian_filter(lamp[..., c], .044 * 64, mode='constant') * k[c] for c in range(3)], -1)
            film(d, 1000, raw, raw + halo)
            look, said = fit(d)
            self.assertEqual([h['sigma'] for h in look['haze']], [.0125, .044, .14, .34])
            np.testing.assert_allclose(look['haze'][1]['rgb'], k, rtol=.1)
            for h in look['haze'][:1] + look['haze'][2:]: np.testing.assert_allclose(h['rgb'], 0, atol=.01)
            self.assertAlmostEqual(look['exposure']['1000'], 0, delta=.05)
            self.assertIn('frames with a light in view: [1000]', said)


if __name__ == '__main__': unittest.main()
