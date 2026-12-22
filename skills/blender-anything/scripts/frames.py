#!/usr/bin/env python3
"""Frames from a video, and the sheets used to read them.

    python frames.py extract video.mp4 work/frames --fps 4     # f_001.jpg ... plus when it was filmed
    python frames.py sheet  work/frames out.jpg --every 4      # contact sheet for an overview
    python frames.py grid   work/frames out.jpg 12 40          # pixel grid, for marking points
    python frames.py crop   work/frames out.jpg 12:100,680,620,1280 --scale 2   # close-up with rulers

`extract` turns HDR video (HLG or PQ) into ordinary sRGB frames, and warns when the picture jumps in size, which
means the lens or zoom changed. Needs ffmpeg/ffprobe on PATH, numpy and Pillow.
"""
import argparse, collections, json, os, re, shutil, subprocess, tempfile
import numpy as np
from PIL import Image, ImageDraw


def load(d, n): return Image.open(os.path.join(d, f'f_{int(n):03d}.jpg')).convert('RGB')


def frame_files(d): return [f for f in os.listdir(d) if re.fullmatch(r'f_\d{3,}\.jpg', f)]


# ------------------------------------------------------------------ HDR
HDR = {'arib-std-b67': 'HLG', 'smpte2084': 'PQ'}


def hdr_to_srgb(v, kind):
    """(..., 3) HDR signal 0..1 in BT.2020 -> sRGB 0..1. HDR reference white (203 nits, BT.2408) becomes white."""
    v = np.asarray(v, float)
    if kind == 'HLG':
        e = np.where(v <= .5, v * v / 3, (np.exp((v - .55991073) / .17883277) + .28466892) / 12)
        x = e * np.maximum(e @ [.2627, .678, .0593], 1e-9)[..., None] ** .2 * 1000 / 203             # as shown on a 1000 nit screen
    else:
        q = v ** (32 / 2523); x = (np.maximum(q - 107 / 128, 0) / (2413 / 128 - 2392 / 128 * q)) ** (8192 / 1305) * 10000 / 203
    x = np.maximum(x @ np.array([[1.6605, -.5876, -.0728], [-.1246, 1.1329, -.0083], [-.0182, -.1006, 1.1187]]).T, 0)
    m = x.max(-1, keepdims=True); t = np.maximum(m - .8, 0); x = x * np.where(m > .8, (.8 + .2 * t / (t + .2)) / np.maximum(m, 1e-9), 1)       # leave all but the brightest alone, keep hue
    return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def write_lut(path, kind, n=65):
    """A .cube file, because many ffmpeg builds lack the zscale filter HDR conversion usually needs."""
    g = np.linspace(0, 1, n); b, gr, r = np.meshgrid(g, g, g, indexing='ij')
    with open(path, 'w') as f: f.write(f'LUT_3D_SIZE {n}\n'); np.savetxt(f, hdr_to_srgb(np.stack([r, gr, b], -1).reshape(-1, 3), kind), fmt='%.5f')


# ------------------------------------------------------------------ lens and zoom changes
ZOOMS, THUMB, BIG = (1 / 2.2, 1 / 2, 1 / 1.8, 1, 1.8, 2, 2.2), 96, 384
WINDOW = np.outer(np.hanning(THUMB), np.hanning(THUMB))


def alike(a, b):
    """Correlation of two thumbnails after the best shift, or -1 when they barely overlap or are blank."""
    A, B = [np.fft.rfft2((x - x.mean()) * WINDOW) for x in (a, b)]; X = A * np.conj(B); r = np.fft.irfft2(X / (np.abs(X) + 1e-9)); best = -1.0
    for q in np.argsort(r.ravel())[-3:]:
        dy, dx = [(int(i) + THUMB // 2) % THUMB - THUMB // 2 for i in np.unravel_index(q, r.shape)]
        p = a[max(dy, 0):THUMB + min(dy, 0), max(dx, 0):THUMB + min(dx, 0)]; t = b[max(-dy, 0):THUMB + min(-dy, 0), max(-dx, 0):THUMB + min(-dx, 0)]
        if p.size >= THUMB ** 2 / 4 and p.std() > 4 and t.std() > 4: best = max(best, float(np.corrcoef(p.ravel(), t.ravel())[0, 1]))
    return best


def thumbs(im):
    """The middle of a frame at each zoom, all the same size."""
    out = {}
    for z in {max(z, 1) for z in ZOOMS} | {max(1 / z, 1) for z in ZOOMS}:
        c = BIG / 2 / z; out[z] = np.asarray(Image.fromarray(im).resize((THUMB, THUMB), Image.BOX if z == 1 else Image.BILINEAR, box=(BIG / 2 - c, BIG / 2 - c, BIG / 2 + c, BIG / 2 + c)), float)
    return out


def zoom_jumps(video, fps=12, apart=5):
    """[(seconds, factor)] where the picture suddenly gets about 2x larger or smaller. Slow zooms look like walking and are not found."""
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', video, '-vf', f'fps={fps}:round=up,scale={BIG}:{BIG}', '-pix_fmt', 'gray', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    past, found, k = collections.deque(maxlen=apart), [], 0
    with p:
        while len(raw := p.stdout.read(BIG * BIG)) == BIG * BIG:
            now = thumbs(np.frombuffer(raw, np.uint8).reshape(BIG, BIG))
            for gap, gain in ((1, .2), (apart, .3)):                                 # a cut between lenses, then a quick animated zoom
                if len(past) < gap: continue
                s = [alike(past[-gap][max(z, 1)], now[max(1 / z, 1)]) for z in ZOOMS]; i = int(np.argmax(s))
                if ZOOMS[i] != 1 and s[i] >= .8 and s[i] - max(s[ZOOMS.index(1)], 0) >= gain:
                    if not found or k / fps - found[-1][0] > 1: found.append((k / fps, ZOOMS[i]))
                    break
            past.append(now); k += 1
    if p.returncode: raise subprocess.CalledProcessError(p.returncode, 'ffmpeg')
    return found


def extract(a):
    os.makedirs(a.dir, exist_ok=True)
    j = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', a.video], capture_output=True, text=True, check=True).stdout)
    v = next(s for s in j['streams'] if s['codec_type'] == 'video')
    new = tempfile.mkdtemp(prefix='.extract_', dir=a.dir); hdr = HDR.get(v.get('color_transfer')); look = ''
    try:
        if hdr:
            write_lut(os.path.join(new, 'hdr.cube'), hdr)
            look = ',scale=in_color_matrix=bt2020,format=gbrp16le,lut3d=hdr.cube:interp=tetrahedral,scale=out_color_matrix=bt601:out_range=pc,format=yuvj420p'
        # round=up: frame k is the one at (k - 1) / fps seconds. ffmpeg's default hands back a frame about 0.1 s later.
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', os.path.abspath(a.video), '-vf', f'fps={a.fps}:round=up{look}', '-q:v', '2', 'f_%03d.jpg'], check=True, cwd=new)       # cwd: a path inside a filter would need escaping
        for f in frame_files(a.dir): os.remove(os.path.join(a.dir, f))
        for f in frame_files(new): os.replace(os.path.join(new, f), os.path.join(a.dir, f))
    finally:
        shutil.rmtree(new, ignore_errors=True)
    n = len(frame_files(a.dir)); im = load(a.dir, 1)
    print(f"{n} frames, {im.width}x{im.height} after rotation, {float(j['format']['duration']):.1f}s, colour transfer {v.get('color_transfer')}")
    print('filmed (UTC, convert to local time before assuming daylight):', j['format'].get('tags', {}).get('creation_time', 'unknown'))
    if hdr: print(f'HDR video ({hdr}) converted to sRGB. Highlights brighter than white are squeezed, so do not read light levels from them.')
    try: jumps = zoom_jumps(a.video)
    except (OSError, subprocess.CalledProcessError) as e: jumps = []; print('could not check for lens changes:', e)
    for t, z in jumps:
        k = min(int(t * a.fps) + 1, n)
        print(f'WARNING: the picture changes size about {max(z, 1 / z):.0f}x near {t:.1f}s (around frame {k}): probably a lens or zoom change. The solver assumes one lens, so mark frames from one side of it only.')


def tile(ims, cols, gap=4):
    w, h = max(i.width for i in ims), max(i.height for i in ims); S = Image.new('RGB', (cols * (w + gap), -(-len(ims) // cols) * (h + gap)))
    for k, i in enumerate(ims): S.paste(i, (k % cols * (w + gap), k // cols * (h + gap)))
    return S


def sheet(a):
    out = []
    for n in range(1, len(frame_files(a.dir)) + 1, a.every):
        i = load(a.dir, n); i.thumbnail((a.width, a.width * 2)); ImageDraw.Draw(i).text((4, 4), f'#{n}', fill=(255, 255, 0)); out.append(i)
    per = a.cols * 3
    for p in range(0, len(out), per):
        f = a.out if p == 0 else a.out.replace('.', f'_{p // per + 1}.'); tile(out[p:p + per], a.cols).save(f, quality=92); print(f)


def grid(a):
    out = []
    for n in a.items:
        im = load(a.dir, n); g = im.copy(); d = ImageDraw.Draw(g)
        for x in range(0, im.width, 100): d.line((x, 0, x, im.height), fill=(0, 255, 255))
        for y in range(0, im.height, 100): d.line((0, y, im.width, y), fill=(0, 255, 255))
        im = Image.blend(im, g, .35); d = ImageDraw.Draw(im)
        for x in range(100, im.width, 100): d.text((x + 2, 2), str(x), fill=(255, 255, 0)); d.text((x + 2, im.height - 14), str(x), fill=(255, 255, 0))
        for y in range(100, im.height, 100): d.text((2, y + 1), str(y), fill=(255, 255, 0)); d.text((im.width - 30, y + 1), str(y), fill=(255, 255, 0))
        d.rectangle((0, 0, 50, 14), fill=0); d.text((4, 2), f'#{n}', fill=(255, 255, 255)); out.append(im)
    tile(out, len(out), 10).save(a.out, quality=93); print(a.out, 'pixel x in the k-th panel = sheet x - k * (frame width + 10)')


def crop(a):
    out = []
    for it in a.items:
        n, b = it.split(':'); x0, y0, x1, y1 = map(int, b.split(',')); k = a.scale
        im = load(a.dir, n).crop((x0, y0, x1, y1)).resize((int((x1 - x0) * k), int((y1 - y0) * k)), Image.LANCZOS); d = ImageDraw.Draw(im)
        for x in range((x0 // 50 + 1) * 50, x1, 50): d.line(((x - x0) * k, 0, (x - x0) * k, 6), fill=(255, 255, 0)); d.text(((x - x0) * k + 2, 0), str(x), fill=(255, 255, 0))
        for y in range((y0 // 50 + 1) * 50, y1, 50): d.line((0, (y - y0) * k, 6, (y - y0) * k), fill=(0, 255, 255)); d.text((8, (y - y0) * k - 5), str(y), fill=(0, 255, 255))
        d.text((im.width - 40, im.height - 14), f'#{n}', fill=(255, 60, 60)); out.append(im)
    tile(out, len(out)).save(a.out, quality=93); print(a.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='c', required=True)
    e = s.add_parser('extract'); e.add_argument('video'); e.add_argument('dir'); e.add_argument('--fps', type=float, default=4); e.set_defaults(f=extract)
    e = s.add_parser('sheet'); e.add_argument('dir'); e.add_argument('out'); e.add_argument('--every', type=int, default=4); e.add_argument('--cols', type=int, default=6); e.add_argument('--width', type=int, default=340); e.set_defaults(f=sheet)
    e = s.add_parser('grid'); e.add_argument('dir'); e.add_argument('out'); e.add_argument('items', nargs='+'); e.set_defaults(f=grid)
    e = s.add_parser('crop'); e.add_argument('dir'); e.add_argument('out'); e.add_argument('items', nargs='+'); e.add_argument('--scale', type=float, default=2); e.set_defaults(f=crop)
    a = p.parse_args(); a.f(a)
