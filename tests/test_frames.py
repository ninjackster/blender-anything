"""Frame k must be the picture filmed at (k - 1) / fps seconds: the solver and the camera path both count on it."""
import argparse, contextlib, io, os, shutil, subprocess, sys, tempfile, unittest
from unittest import mock
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'skills', 'blender-anything', 'scripts'))
import frames


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
class Timing(unittest.TestCase):
    def check(self, rate, fps):
        with tempfile.TemporaryDirectory() as d:
            n = int(3 * rate); clip = os.path.join(d, 'clip.mp4'); grey = 20 + 2 * np.arange(n)      # each film frame is a shade brighter than the last
            film = np.broadcast_to(grey[:, None, None], (n, 64, 64)).astype(np.uint8).tobytes()
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '64x64', '-r', str(rate), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '4', clip], input=film, check=True)
            with contextlib.redirect_stdout(io.StringIO()): frames.extract(argparse.Namespace(video=clip, dir=os.path.join(d, 'f'), fps=fps))
            for k in range(1, int(3 * fps)):
                shot = (np.asarray(frames.load(os.path.join(d, 'f'), k).convert('L'), float).mean() - 20) / 2 / rate
                self.assertLess(abs(shot - (k - 1) / fps), 1.5 / rate, f'frame {k}')

    def test_four_a_second_from_thirty(self): self.check(30, 4)

    def test_two_a_second_from_twenty_four(self): self.check(24, 2)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
class Rerun(unittest.TestCase):
    def test_fewer_frames_leave_no_old_ones(self):
        with tempfile.TemporaryDirectory() as d:
            clip = os.path.join(d, 'clip.mp4'); out = os.path.join(d, 'f')
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=64x64:rate=24:duration=3', '-pix_fmt', 'yuv420p', clip], check=True)
            with contextlib.redirect_stdout(io.StringIO()): frames.extract(argparse.Namespace(video=clip, dir=out, fps=4))
            self.assertEqual(len(os.listdir(out)), 12)
            for name in ['notes.txt', 'f_040_points.jpg', 'f_old.jpg']: open(os.path.join(out, name), 'w').close()
            said = io.StringIO()
            with contextlib.redirect_stdout(said): frames.extract(argparse.Namespace(video=clip, dir=out, fps=2))
            self.assertEqual(sorted(os.listdir(out)), sorted([f'f_{k:03d}.jpg' for k in range(1, 7)] + ['notes.txt', 'f_040_points.jpg', 'f_old.jpg']))
            self.assertTrue(said.getvalue().startswith('6 frames'), said.getvalue())

    def test_a_failed_extraction_keeps_the_frames_there_were(self):
        with tempfile.TemporaryDirectory() as d:
            clip = os.path.join(d, 'clip.mp4'); out = os.path.join(d, 'f')
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=64x64:rate=24:duration=3', '-pix_fmt', 'yuv420p', clip], check=True)
            with contextlib.redirect_stdout(io.StringIO()): frames.extract(argparse.Namespace(video=clip, dir=out, fps=4))
            real = subprocess.run

            def ffmpeg_fails(cmd, *args, **kwargs):
                if cmd[0] == 'ffmpeg': raise subprocess.CalledProcessError(1, cmd)
                return real(cmd, *args, **kwargs)

            with mock.patch.object(frames.subprocess, 'run', ffmpeg_fails), self.assertRaises(subprocess.CalledProcessError):
                frames.extract(argparse.Namespace(video=clip, dir=out, fps=2))
            self.assertEqual(sorted(os.listdir(out)), [f'f_{k:03d}.jpg' for k in range(1, 13)])


COLOURS = np.array([[235, 235, 235], [128, 128, 128], [190, 50, 40], [50, 140, 70], [50, 80, 180], [150, 100, 60]])


def hdr_signal(srgb, kind):
    """The textbook way round: sRGB to a BT.2020 HDR signal, with white at 203 nits."""
    s = srgb / 255; lin = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4) @ np.array([[.6274, .3293, .0433], [.0691, .9195, .0114], [.0164, .0880, .8956]]).T
    if kind == 'arib-std-b67':
        d = lin * .203; e = d * (d @ [.2627, .678, .0593])[:, None] ** (1 / 1.2 - 1); return np.where(e <= 1 / 12, np.sqrt(3 * e), .17883277 * np.log(np.maximum(12 * e - .28466892, 1e-9)) + .55991073)
    y = (lin * .0203) ** (1305 / 8192); return ((107 / 128 + 2413 / 128 * y) / (1 + 2392 / 128 * y)) ** (2523 / 32)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
class Hdr(unittest.TestCase):
    def check(self, transfer):
        with tempfile.TemporaryDirectory() as d:
            d = os.path.join(d, "Jo's clips, [new]"); os.mkdir(d); clip = os.path.join(d, 'clip.mkv')            # characters that ffmpeg filters treat specially
            film = np.broadcast_to(np.repeat(hdr_signal(COLOURS, transfer), 64, 0), (30, 64, 384, 3))
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', '384x64', '-r', '30', '-i', '-', '-vf', f'scale=out_color_matrix=bt2020:out_range=tv,format=yuv422p10le,setparams=color_primaries=bt2020:color_trc={transfer}:colorspace=bt2020nc:range=tv',
                            '-c:v', 'ffv1', '-color_primaries', 'bt2020', '-color_trc', transfer, '-colorspace', 'bt2020nc', '-color_range', 'tv', clip], input=(film * 65535).round().astype('<u2').tobytes(), check=True)
            said = io.StringIO()
            with contextlib.redirect_stdout(said): frames.extract(argparse.Namespace(video=clip, dir=os.path.join(d, 'f'), fps=4))
            self.assertIn('converted to sRGB', said.getvalue()); self.assertEqual(sorted(os.listdir(os.path.join(d, 'f'))), [f'f_{k:03d}.jpg' for k in range(1, 5)])
            got = np.asarray(frames.load(os.path.join(d, 'f'), 1), float)[32, 32::64]
            self.assertLess(np.abs(got - COLOURS).max(), 5, got)

    def test_hlg_as_phones_film_it(self): self.check('arib-std-b67')

    def test_pq(self): self.check('smpte2084')

    def test_highlights_keep_their_order(self):
        for kind in ('HLG', 'PQ'):
            v = frames.hdr_to_srgb(np.repeat(np.linspace(0, 1, 200)[:, None], 3, 1), kind); self.assertTrue((np.diff(v[:, 0]) >= -1e-9).all()); self.assertLessEqual(v.max(), 1)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
class LensChange(unittest.TestCase):
    """A smooth pan over one frame of a sample film. The sample films themselves are 4 frames a second, too few to judge this on."""

    def pan(self, d, zoom):
        still = os.path.join(d, 'still.png'); clip = os.path.join(d, 'clip.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-i', os.path.join(os.path.dirname(__file__), '..', 'examples', 'courtyard', 'clip.mp4'), '-frames:v', '1', still], check=True)
        im = Image.open(still).convert('RGB'); w, h = im.size; film = []
        for k in range(96):                                                     # 4 s at 24 a second
            c = .3 / zoom(k / 24); x, y = w * (.4 + .05 * k / 24), h * (.55 + .02 * np.sin(k / 9)); film.append(im.resize((270, 480), Image.BICUBIC, box=(x - c * w, y - c * h, x + c * w, y + c * h)).tobytes())
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '270x480', '-r', '24', '-i', '-', '-pix_fmt', 'yuv420p', clip], input=b''.join(film), check=True); return clip

    def jumps(self, zoom):
        with tempfile.TemporaryDirectory() as d: return frames.zoom_jumps(self.pan(d, zoom))

    def test_one_lens_is_quiet(self): self.assertEqual(self.jumps(lambda t: 1), [])

    def test_walking_closer_is_quiet(self): self.assertEqual(self.jumps(lambda t: 1 + .15 * t), [])

    def test_a_cut_either_way(self):
        for zoom, sign in ((lambda t: 1 + (t >= 2), 1), (lambda t: 2 - (t >= 2), -1)):
            found = self.jumps(zoom); self.assertEqual(len(found), 1, found); self.assertAlmostEqual(found[0][0], 2, delta=.15); self.assertEqual(np.sign(np.log(found[0][1])), sign)

    def test_a_quick_zoom(self):
        found = self.jumps(lambda t: 1 + np.clip((t - 2) / .3, 0, 1)); self.assertEqual(len(found), 1, found); self.assertAlmostEqual(found[0][0], 2.2, delta=.3)

    def test_extract_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            clip = self.pan(d, lambda t: 1 + (t >= 2)); said = io.StringIO()
            with contextlib.redirect_stdout(said): frames.extract(argparse.Namespace(video=clip, dir=os.path.join(d, 'f'), fps=4))
            self.assertRegex(said.getvalue(), r'WARNING: .* 2x near 2\.\ds \(around frame 9\)')


if __name__ == '__main__': unittest.main()
