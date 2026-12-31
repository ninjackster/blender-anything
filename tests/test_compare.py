"""compare.py must pair each frame with its own render and report colour ratios from the patches asked for, past frame 999 too."""
import json, os, subprocess, sys, tempfile, unittest
import numpy as np
from PIL import Image

SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'skills', 'blender-anything', 'scripts', 'compare.py')


def run(*args):
    r = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def vid(d, f, im): im.save(os.path.join(d, f'f_{f:03d}.jpg'), quality=100, subsampling=0)


def ren(d, f, im): im.save(os.path.join(d, f'r_{f:03d}.png'))


class Sheet(unittest.TestCase):
    def test_each_tile_is_the_video_frame_then_its_render(self):
        with tempfile.TemporaryDirectory() as d:
            colours = {7: ((200, 40, 40), (40, 200, 40)), 999: ((40, 40, 200), (200, 200, 40)), 1000: ((200, 40, 200), (40, 200, 200))}
            for f, (v, r) in colours.items(): vid(d, f, Image.new('RGB', (40, 20), v)); ren(d, f, Image.new('RGB', (20, 10), r))
            out = os.path.join(d, 'sheet.jpg'); said = run('sheet', d, d, out, '7', '999', '1000', '--width', '40', '--cols', '2')
            S = Image.open(out).convert('RGB')
            self.assertEqual(S.size, (182, 54)); self.assertIn('(182, 54)', said)
            for (x, y), f in zip([(0, 0), (98, 0), (0, 34)], colours):
                for dx, want in zip((20, 64), colours[f]): np.testing.assert_allclose(S.getpixel((x + dx, y + 10)), want, atol=6, err_msg=f'frame {f}')


class Colour(unittest.TestCase):
    def test_ratios_come_from_the_patch_in_video_pixels(self):
        with tempfile.TemporaryDirectory() as d:
            for f, video in [(7, (188, 128, 64)), (1000, (64, 128, 188))]:
                im = Image.new('RGB', (80, 40), (0, 255, 0)); im.paste(video, (40, 0, 80, 40)); vid(d, f, im)
                im = Image.new('RGB', (40, 20), (255, 0, 255)); im.paste((188, 188, 188), (20, 0, 40, 20)); ren(d, f, im)      # half the video's size
            vid(d, 999, Image.new('RGB', (80, 40)))                                                                           # no render, so no line
            patches = os.path.join(d, 'patches.json')
            with open(patches, 'w') as out: json.dump({'wall': [[f, 50, 10, 70, 30] for f in (7, 999, 1000)]}, out)
            lines = run('colour', d, d, patches).splitlines()[1:]
            self.assertEqual([line.split()[:2] for line in lines], [['wall', '7'], ['wall', '1000']])
            # in linear light 64, 128 and 188 are 0.0513, 0.2159 and 0.5029
            for line, rg, bg in [(lines[0], 2.33, .24), (lines[1], .24, 2.33)]:
                n = [float(x) for x in line.replace('[', ' ').replace(']', ' ').split()[2:]]
                np.testing.assert_allclose(n, [rg, bg, 1, 1, rg, 1, bg, .43], atol=.051, err_msg=line)


if __name__ == '__main__': unittest.main()
