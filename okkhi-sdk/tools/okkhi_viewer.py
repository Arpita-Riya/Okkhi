#!/usr/bin/env python3
"""okkhi-viewer: live left / right / depth view through pyokkhi (no ROS).

    okkhi-viewer --left L.yaml --right R.yaml [--no-depth] [--exposure 300]

Shows the rectified left and right eyes (raw if uncalibrated) and a depth
colour map (near = red, far = blue), with the grab rate and stamp source.
q or Escape quits. The device opens only once: stop the ROS driver first.
"""

import argparse
import threading
import time
import tkinter as tk

import numpy as np
import pyokkhi


def colorize(depth, near, far):
    """Depth (m, NaN invalid) to an RGB image: red near, blue far, black invalid."""
    t = np.clip((depth - near) / (far - near), 0.0, 1.0)
    t = np.nan_to_num(t, nan=-1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0, 1)
    rgb = (np.dstack([r, g, b]) * 255).astype(np.uint8)
    rgb[t < 0] = 0
    return rgb


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--left', default='')
    ap.add_argument('--right', default='')
    ap.add_argument('--no-depth', action='store_true')
    ap.add_argument('--exposure', type=int, default=None,
                    help='manual exposure_time_absolute (100 us units)')
    ap.add_argument('--near', type=float, default=0.5)
    ap.add_argument('--far', type=float, default=5.0)
    ap.add_argument('--scale', type=int, default=2, help='display downscale')
    ap.add_argument('--secs', type=float, default=0, help='quit after N s (0 = never)')
    a = ap.parse_args()

    controls = []
    if a.exposure is not None:
        controls = [('auto_exposure', 1), ('exposure_time_absolute', a.exposure)]
    cam = pyokkhi.Camera()
    cam.open(left_calibration=a.left, right_calibration=a.right, controls=controls)
    calibrated = bool(a.left and a.right)
    want_depth = calibrated and not a.no_depth

    state = {'frame': None, 'n': 0, 'run': True}
    lock = threading.Lock()

    def grabber():
        while state['run']:
            f = cam.grab(rectify=calibrated, depth=want_depth, timeout_ms=500)
            if f is not None:
                with lock:
                    state['frame'] = f
                    state['n'] += 1

    th = threading.Thread(target=grabber, daemon=True)
    th.start()

    root = tk.Tk()
    root.title('okkhi-viewer (okkhi-sdk)')
    label = tk.Label(root)
    label.pack()
    status = tk.Label(root, font=('monospace', 10), anchor='w', justify='left')
    status.pack(fill='x')
    t0 = time.monotonic()
    rate = {'t': t0, 'n': 0, 'hz': 0.0}

    def quit_(*_):
        state['run'] = False
        root.destroy()

    root.bind('q', quit_)
    root.bind('<Escape>', quit_)
    root.protocol('WM_DELETE_WINDOW', quit_)

    def update():
        if not state['run']:
            return
        with lock:
            f, n = state['frame'], state['n']
            state['frame'] = None
        now = time.monotonic()
        if now - rate['t'] >= 1.0:
            rate['hz'] = (n - rate['n']) / (now - rate['t'])
            rate['t'], rate['n'] = now, n
        if f is not None:
            s = a.scale
            l = f.left_rect if f.left_rect is not None else f.left
            r = f.right_rect if f.right_rect is not None else f.right
            top = np.hstack([l[::s, ::s, ::-1], r[::s, ::s, ::-1]])  # BGR -> RGB
            if f.depth is not None:
                d = colorize(f.depth[::s, ::s], a.near, a.far)
                valid = np.isfinite(f.depth).mean() * 100
                med = np.nanmedian(f.depth) if valid > 0 else float('nan')
                bottom = np.hstack([d, np.zeros_like(d)])
                vis = np.vstack([top, bottom])
                dtxt = f'  depth valid {valid:.0f}% median {med:.2f} m'
            else:
                vis = top
                dtxt = ''
            h, w = vis.shape[:2]
            ppm = b'P6 %d %d 255 ' % (w, h) + np.ascontiguousarray(vis).tobytes()
            photo = tk.PhotoImage(data=ppm, format='PPM')
            label.configure(image=photo)
            label.image = photo
            st = cam.stats()
            status.configure(text=(
                f'frame {f.frame_number}  {rate["hz"]:.1f} Hz  stamp: {f.stamp_source[:22]}'
                f'  dropped {st["stale_dropped"]}{dtxt}'))
        if a.secs and now - t0 > a.secs:
            quit_()
            return
        root.after(15, update)

    root.after(15, update)
    root.mainloop()
    state['run'] = False
    th.join(timeout=2)
    cam.close()


if __name__ == '__main__':
    main()
