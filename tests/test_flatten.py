"""flatten.py must lay a surface out flat, u to the right and v up, from the frame asked for, past frame 999 too."""
import json, os, subprocess, sys, tempfile, unittest
import numpy as np
from PIL import Image, ImageDraw

SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'skills', 'blender-anything', 'scripts', 'flatten.py')
RED, GREEN, BLUE, GREY = (200, 40, 40), (40, 200, 40), (40, 40, 200), (120, 120, 120)


def scene(d, *frames):
    """A camera 2 m above the origin looking straight down, so (x, y) on the ground is at pixel (100 + 50x, 100 - 50y)."""
    cam = {'pos': [0, 0, 2], 'R': [[1, 0, 0], [0, -1, 0], [0, 0, -1]]}
    ground = {'origin': [0, 0, 0], 'u': [1, 0, 0], 'v': [0, 1, 0], 'normal': [0, 0, 1], 'd': 0}
    path = os.path.join(d, 'solution.json')
    with open(path, 'w') as f: json.dump({'f': 100, 'k1': 0, 'image_size': [200, 200], 'cameras': {str(k): cam for k in frames}, 'surfaces': {'ground': ground}, 'points': {}}, f)
    return path


def run(*args):
    r = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


class Flatten(unittest.TestCase):
    def test_colour_sheet_of_two_frames(self):
        with tempfile.TemporaryDirectory() as d:
            quarters = {7: (RED, GREEN, BLUE, GREY), 1000: (GREY, BLUE, GREEN, RED)}          # top left, top right, bottom left, bottom right
            for k, c in quarters.items():
                im = Image.new('RGB', (200, 200)); draw = ImageDraw.Draw(im)
                for i, colour in enumerate(c): x, y = i % 2 * 100, i // 2 * 100; draw.rectangle((x, y, x + 99, y + 99), fill=colour)
                im.save(os.path.join(d, f'f_{k:03d}.jpg'), quality=100, subsampling=0)
            out = os.path.join(d, 'out.png'); said = run(scene(d, 7, 1000), d, out, '7', '1000', '--colour', '--box', '-1', '1', '-1', '1', '--ppm', '50')
            S = Image.open(out).convert('RGB')
            self.assertEqual(S.size, (212, 106)); self.assertIn('(212, 106)', said)
            for left, k in [(0, 7), (106, 1000)]:
                for (x, y), want in zip([(42, 35), (70, 35), (42, 65), (70, 65)], quarters[k]): np.testing.assert_allclose(S.getpixel((left + x, y)), want, atol=6, err_msg=f'frame {k} at {x}, {y}')

    def test_without_colour_a_joint_stands_out_in_grey(self):
        with tempfile.TemporaryDirectory() as d:
            im = Image.new('RGB', (200, 200), (150, 120, 90)); ImageDraw.Draw(im).rectangle((109, 0, 111, 199), fill=(110, 90, 70))       # a joint at u = 0.2
            im.save(os.path.join(d, 'f_1000.jpg'), quality=100, subsampling=0)
            out = os.path.join(d, 'out.png'); run(scene(d, 1000), d, out, '1000', '--box', '-1', '1', '-1', '1', '--ppm', '50')
            a = np.asarray(Image.open(out).convert('RGB'), float)[20:80, 40:90]        # clear of the tick labels
            np.testing.assert_array_equal(a[..., 0], a[..., 1]); np.testing.assert_array_equal(a[..., 1], a[..., 2])
            row = a[30, :, 0]                                                          # columns 40 to 89; the joint is near column 60
            self.assertAlmostEqual(int(row.argmin()) + 40, 60, delta=1); self.assertLess(row.min(), 60); self.assertAlmostEqual(row[45], 128, delta=10)

    def test_mark_gives_the_pixel(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run(scene(d, 1000), d, '--mark', '1000:0.5,0.5').strip(), '1000:0.5,0.5 [125.0, 75.0]')


if __name__ == '__main__': unittest.main()
