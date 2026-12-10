import tkinter as tk
from tkinter import ttk, messagebox, filedialog, colorchooser
import multiprocessing as mp
import queue
import time
import pygame
import sys
import os
from screeninfo import get_monitors
import cv2
import datetime
from PIL import Image, ImageTk
import numpy as np
import threading
import math
import random
import screen_brightness_control as sbc
import json

# === SECTION 1: CONSTANTS ===
MIN_SPATIAL_FREQ = 0.01
MAX_SPATIAL_FREQ = 1.0
MIN_FLICKER_FREQ = 0.5
MAX_FLICKER_FREQ = 60.0
DEFAULT_FLICKER_FREQ = 10.0
DEFAULT_VIEWING_DISTANCE_CM = 30.0
DEFAULT_SCREEN_DIAGONAL_INCH = 24
DEFAULT_SCREEN_WIDTH_PX = 1920
DEFAULT_SCREEN_HEIGHT_PX = 1080

TARGET_CAMERA_FPS = 30
FALLBACK_FPS = 30.0
CAMERA_W = 640
CAMERA_H = 480
PREVIEW_EVERY_N = 3
DISPLAY_FPS = 60

# === SECTION 2: UTILITIES ===
def compute_screen_angle_deg(distance_cm, screen_diagonal_inch, screen_width_px, screen_height_px):
    diagonal_cm = screen_diagonal_inch * 2.54
    screen_width_cm = diagonal_cm * screen_width_px / math.sqrt(screen_width_px**2 + screen_height_px**2)
    angle_rad = 2 * math.atan((screen_width_cm / 2) / distance_cm)
    return math.degrees(angle_rad)

def spatial_freq_to_period_px(spatial_freq_cyc_deg, screen_width_deg, screen_width_px):
    if spatial_freq_cyc_deg <= 0:
        return 50
    deg_per_cycle = 1.0 / spatial_freq_cyc_deg
    period_px = (deg_per_cycle / screen_width_deg) * screen_width_px
    return max(2, int(period_px))

def generate_grating_frame(width, height, period_px, phase, contrast, gamma, color_rgb, pattern_type='sinusoidal'):
    if period_px < 2:
        period_px = 2

    x = np.arange(width, dtype=np.float32)
    norm_x = ((x - phase) % period_px) / period_px

    if pattern_type == 'sinusoidal':
        intensity = 0.5 + 0.5 * np.sin(2 * np.pi * norm_x)
    elif pattern_type == 'square':
        intensity = (norm_x < 0.5).astype(np.float32)
    elif pattern_type == 'sawtooth':
        intensity = norm_x.copy()
    elif pattern_type == 'random':
        intensity = np.random.rand(width).astype(np.float32)
    else:
        intensity = 0.5 + 0.5 * np.sin(2 * np.pi * norm_x)

    intensity = 0.5 + (intensity - 0.5) * contrast
    intensity = np.clip(intensity, 0.0, 1.0)
    corrected = intensity ** (1.0 / gamma)
    vals = (corrected * 255.0).astype(np.uint8)

    img = np.empty((height, width, 3), dtype=np.uint8)
    for c in range(3):
        img[:, :, c] = (vals.astype(np.uint16) * color_rgb[c] // 255).astype(np.uint8)
    return img

def generate_uniform_frame(width, height, intensity, gamma, color_rgb):
    intensity = max(0.0, min(1.0, float(intensity)))
    corrected = intensity ** (1.0 / gamma) if gamma > 0 else intensity
    val = int(corrected * 255)
    r = int(color_rgb[0] * val / 255)
    g = int(color_rgb[1] * val / 255)
    b = int(color_rgb[2] * val / 255)
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = r
    img[:, :, 1] = g
    img[:, :, 2] = b
    return img

# === SECTION 3: DISPLAY PROCESS ===
def display_process(command_queue, monitor_index, screen_params_queue):
    pygame.init()
    monitors = get_monitors()
    m = monitors[monitor_index]
    width, height = m.width, m.height
    os.environ['SDL_VIDEO_WINDOW_POS'] = f"{m.x},{m.y}"
    screen = pygame.display.set_mode((width, height), pygame.NOFRAME | pygame.HWSURFACE | pygame.DOUBLEBUF)
    pygame.display.set_caption("Stimulus")
    clock = pygame.time.Clock()

    screen_width_deg = 100.0
    try:
        screen_params = screen_params_queue.get(timeout=2)
        screen_width_deg = screen_params.get('screen_width_deg', 100.0)
    except Exception:
        pass

    stimulus_active = False
    phase = 0.0
    stimulus_time = 0.0
    last_time = time.time()
    current_params = {
        'period_px': 50,
        'contrast': 1.0,
        'gamma': 2.2,
        'color_rgb': (255, 255, 255),
        'velocity_deg_sec': 12.0,
        'direction': 1,
        'pattern_type': 'sinusoidal',
        'flicker_freq_hz': DEFAULT_FLICKER_FREQ,
    }

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        try:
            cmd = command_queue.get_nowait()
            if cmd[0] == "START":
                params = cmd[1]
                spatial_freq = params.get('spatial_freq_cyc_deg', 0.2)
                period_px = spatial_freq_to_period_px(spatial_freq, screen_width_deg, width)
                current_params.update({
                    'period_px': period_px,
                    'contrast': params.get('contrast', 1.0),
                    'gamma': params.get('gamma', 2.2),
                    'color_rgb': params.get('color_rgb', (255, 255, 255)),
                    'velocity_deg_sec': params.get('velocity_deg_sec', 12.0),
                    'direction': params.get('direction', 1),
                    'pattern_type': params.get('pattern_type', 'sinusoidal'),
                    'flicker_freq_hz': params.get('flicker_freq_hz', DEFAULT_FLICKER_FREQ),
                })
                stimulus_active = True
                phase = 0.0
                stimulus_time = 0.0
                last_time = time.time()
            elif cmd[0] == "STOP":
                stimulus_active = False
                screen.fill((0, 0, 0))
                pygame.display.flip()
            elif cmd[0] == "QUIT":
                running = False
        except queue.Empty:
            pass

        if stimulus_active:
            now = time.time()
            dt = min(now - last_time, 0.1)
            last_time = now
            stimulus_time += dt

            if current_params['pattern_type'] == 'flicker':
                freq_hz = max(0.01, current_params['flicker_freq_hz'])
                cycle_phase = (stimulus_time * freq_hz) % 1.0
                intensity = current_params['contrast'] if cycle_phase < 0.5 else 0.0
                img_array = generate_uniform_frame(
                    width, height, intensity,
                    current_params['gamma'], current_params['color_rgb']
                )
            else:
                vel_px_sec = (current_params['velocity_deg_sec'] / screen_width_deg) * width
                phase += current_params['direction'] * vel_px_sec * dt
                phase %= current_params['period_px']
                img_array = generate_grating_frame(
                    width, height,
                    current_params['period_px'],
                    phase,
                    current_params['contrast'],
                    current_params['gamma'],
                    current_params['color_rgb'],
                    current_params['pattern_type']
                )

            surf = pygame.surfarray.make_surface(img_array.swapaxes(0, 1))
            screen.blit(surf, (0, 0))
            pygame.display.flip()
            clock.tick(DISPLAY_FPS)
        else:
            clock.tick(30)

    pygame.quit()
    sys.exit(0)

# === SECTION 4: CAMERA PROCESS ===
def camera_process(command_queue, video_queue, camera_id=0):
    if sys.platform.startswith('win'):
        backend = getattr(cv2, 'CAP_MSMF', cv2.CAP_ANY)
    elif sys.platform.startswith('linux'):
        backend = getattr(cv2, 'CAP_V4L2', cv2.CAP_ANY)
    else:
        backend = cv2.CAP_ANY

    cap = None
    for i in range(camera_id, camera_id + 5):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            camera_id = i
            break
        cap.release()
        cap = None

    fake_camera = cap is None
    real_fps = FALLBACK_FPS

    if fake_camera:
        print("[Camera] Emulation mode")
    else:
        print(f"[Camera] Camera {camera_id} opened, backend={backend}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
        cap.set(cv2.CAP_PROP_FPS, TARGET_CAMERA_FPS)

        for _ in range(20):
            cap.read()

        t0 = time.time()
        n = 0
        MEASURE_SEC = 1.5
        while time.time() - t0 < MEASURE_SEC:
            ret, _ = cap.read()
            if ret:
                n += 1
        measured = n / (time.time() - t0)
        if measured > 1.0:
            real_fps = measured
        print(f"[Camera] Measured FPS: {real_fps:.1f}")

        try:
            video_queue.put_nowait(("FPS", real_fps))
        except queue.Full:
            pass

    recording = False
    writer = None
    running = True
    preview_counter = 0

    while running:
        try:
            cmd = command_queue.get_nowait()
            if cmd[0] == "START_RECORDING":
                filepath = cmd[1]
                dirname = os.path.dirname(filepath)
                if dirname:
                    os.makedirs(dirname, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                fps_for_write = real_fps if real_fps and real_fps > 1.0 else FALLBACK_FPS
                writer = cv2.VideoWriter(filepath, fourcc, fps_for_write, (CAMERA_W, CAMERA_H))
                recording = True
                try:
                    video_queue.put_nowait(("FILENAME", os.path.basename(filepath)))
                except queue.Full:
                    pass
            elif cmd[0] == "STOP_RECORDING":
                if writer is not None:
                    writer.release()
                writer = None
                recording = False
                try:
                    video_queue.put_nowait(("STOP",))
                except queue.Full:
                    pass
            elif cmd[0] == "QUIT":
                running = False
        except queue.Empty:
            pass

        if fake_camera:
            frame = np.zeros((CAMERA_H, CAMERA_W, 3), dtype=np.uint8)
            cv2.putText(frame, "Camera Emulation", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.001)
                continue

        if recording and writer is not None:
            writer.write(frame)

        if preview_counter % PREVIEW_EVERY_N == 0:
            if fake_camera:
                small_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                if frame.shape[1] != CAMERA_W or frame.shape[0] != CAMERA_H:
                    small = cv2.resize(frame, (CAMERA_W, CAMERA_H))
                else:
                    small = frame
                small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            h, w, _ = small_rgb.shape
            try:
                video_queue.put_nowait(("FRAME", small_rgb.tobytes(), w, h))
            except queue.Full:
                pass
        preview_counter += 1

        if not recording:
            time.sleep(0.01)

    if writer is not None:
        writer.release()
    if cap is not None:
        cap.release()
    sys.exit(0)

# === SECTION 5: MAIN GUI WINDOW ===
class ModernMainWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("OMR-Arena | Stimulation System")
        self.root.geometry("1500x900")
        self.root.configure(bg="#0f1219")
        self.setup_styles()

        self.screen_diagonal = tk.DoubleVar(value=DEFAULT_SCREEN_DIAGONAL_INCH)
        self.viewing_distance = tk.DoubleVar(value=DEFAULT_VIEWING_DISTANCE_CM)
        self.screen_width_px = tk.IntVar(value=DEFAULT_SCREEN_WIDTH_PX)
        self.screen_height_px = tk.IntVar(value=DEFAULT_SCREEN_HEIGHT_PX)
        self.screen_width_deg = 100.0

        self.pattern_type = tk.StringVar(value="sinusoidal")
        self.spatial_freq = tk.DoubleVar(value=0.2)
        self.flicker_freq = tk.DoubleVar(value=DEFAULT_FLICKER_FREQ)
        self.contrast = tk.IntVar(value=100)
        self.gamma = tk.DoubleVar(value=2.2)
        self.velocity = tk.DoubleVar(value=12.0)
        self.direction = tk.IntVar(value=1)
        self.duration = tk.DoubleVar(value=5.0)
        self.color_rgb = (255, 255, 255)
        self.stimulus_brightness = tk.IntVar(value=100)

        self.tests = []

        self.display_queue = mp.Queue()
        self.camera_queue = mp.Queue()
        self.video_queue = mp.Queue()
        self.screen_params_queue = mp.Queue()

        self.real_fps = FALLBACK_FPS

        monitors = get_monitors()
        stim_monitor = 0 if len(monitors) < 2 else 0
        self.display_proc = mp.Process(
            target=display_process,
            args=(self.display_queue, stim_monitor, self.screen_params_queue)
        )
        self.display_proc.start()
        self.camera_proc = mp.Process(
            target=camera_process,
            args=(self.camera_queue, self.video_queue, 0)
        )
        self.camera_proc.start()

        self.update_screen_geometry()
        self.screen_params_queue.put({'screen_width_deg': self.screen_width_deg})

        self.create_widgets()
        self.root.after(100, self.process_video)
        self.root.after(50, self.update_preview_loop)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._preview_phase = 0.0
        self._preview_time = 0.0
        self.original_brightness = None
        self.paused = False
        self.pending_restart_item = None
        self.stop_requested = threading.Event()
        self.series_thread = None
        self.ui_queue = queue.Queue()
        self.root.after(50, self._poll_ui)

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background='#0f1219')
        style.configure('TLabel', background='#0f1219', foreground='#d4d8e8', font=('Inter', 10))
        style.configure('TEntry', fieldbackground='#1e2436', foreground='#ffffff', insertcolor='#ff5e7c', borderwidth=0)
        style.configure('TScale', background='#0f1219', troughcolor='#2a3147', slidercolor='#ff5e7c')
        style.configure('TLabelframe', background='#0f1219', foreground='#ff5e7c', bordercolor='#2a3147')
        style.configure('TLabelframe.Label', background='#0f1219', foreground='#ff5e7c', font=('Inter', 10, 'bold'))
        style.configure('Dark.TLabelframe', background='#0f1219', bordercolor='#2a3147', relief='solid', borderwidth=1)
        style.configure('Dark.TLabelframe.Label', background='#0f1219', foreground='#ff5e7c', font=('Inter', 10, 'bold'))
        style.configure('Dark.TFrame', background='#0f1219')
        style.configure('Dark.TRadiobutton',
                        background='#1e2436', foreground='#ffffff',
                        focuscolor='#ff5e7c', selectcolor='#ff5e7c', font=('Inter', 9))
        style.map('Dark.TRadiobutton',
                  background=[('active', '#ff5e7c'), ('selected', '#ff5e7c')],
                  foreground=[('active', '#ffffff'), ('selected', '#ffffff')])
        style.configure('Dark.TButton',
                        background='#252b3d', foreground='#ffffff',
                        borderwidth=0, font=('Inter', 9, 'bold'))
        style.map('Dark.TButton',
                  background=[('active', '#ff5e7c')],
                  foreground=[('active', '#ffffff')])

    def update_screen_geometry(self):
        self.screen_width_deg = compute_screen_angle_deg(
            self.viewing_distance.get(),
            self.screen_diagonal.get(),
            self.screen_width_px.get(),
            self.screen_height_px.get()
        )
        self.screen_params_queue.put({'screen_width_deg': self.screen_width_deg})

    def set_brightness(self, brightness_percent):
        try:
            sbc.set_brightness(brightness_percent)
        except Exception as e:
            print(f"Failed to change brightness: {e}")

    def create_widgets(self):
        geo_frame = ttk.LabelFrame(self.root, text="Monitor & Geometry", padding=8)
        geo_frame.pack(fill='x', padx=15, pady=(10, 5))
        for i, (label, var) in enumerate([
            ("Diagonal (in):", self.screen_diagonal),
            ("Distance (cm):", self.viewing_distance),
            ("Width (px):", self.screen_width_px),
            ("Height (px):", self.screen_height_px)
        ]):
            ttk.Label(geo_frame, text=label).grid(row=0, column=i * 2, padx=5)
            ttk.Entry(geo_frame, textvariable=var, width=8).grid(row=0, column=i * 2 + 1, padx=5)
        ttk.Button(geo_frame, text="Update", command=self.update_screen_geometry,
                   style='Dark.TButton').grid(row=0, column=8, padx=10)

        main_container = ttk.Frame(self.root)
        main_container.pack(fill='both', expand=True, padx=15, pady=10)

        left_panel = ttk.Frame(main_container)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))

        preview_frame = ttk.LabelFrame(left_panel, text="Stimulus Preview (current settings)", padding=5)
        preview_frame.pack(fill='both', expand=True, pady=5)
        self.preview_canvas = tk.Canvas(preview_frame, bg='#000000', highlightthickness=0, relief='flat')
        self.preview_canvas.pack(fill='both', expand=True)

        cam_frame = ttk.LabelFrame(left_panel, text="Camera", padding=5)
        cam_frame.pack(fill='both', expand=True, pady=5)
        cam_container = ttk.Frame(cam_frame)
        cam_container.pack(fill='both', expand=True)
        cam_container.pack_propagate(False)
        cam_container.config(height=300)
        self.cam_canvas = tk.Canvas(cam_container, bg='#000000', highlightthickness=0)
        self.cam_canvas.pack(fill='both', expand=True)

        right_panel = ttk.Frame(main_container)
        right_panel.pack(side='right', fill='both', expand=True)

        canvas = tk.Canvas(right_panel, bg='#0f1219', highlightthickness=0)
        scrollbar = ttk.Scrollbar(right_panel, orient='vertical', command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor='nw', width=canvas.winfo_width())
        canvas.configure(yscrollcommand=scrollbar.set)

        def _configure_canvas(event):
            canvas.itemconfig("all", width=event.width)
        canvas.bind("<Configure>", _configure_canvas)
        canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        settings_frame = ttk.LabelFrame(scrollable_frame, text="Current Stimulus Settings",
                                        padding=12, style='Dark.TLabelframe')
        settings_frame.pack(fill='x', pady=5)

        row = 0
        ttk.Label(settings_frame, text="Pattern type:").grid(row=row, column=0, sticky='w', pady=6)
        pattern_buttons = ttk.Frame(settings_frame, style='Dark.TFrame')
        pattern_buttons.grid(row=row, column=1, columnspan=3, sticky='w', padx=10)
        for text, val in [("Sinusoidal", "sinusoidal"), ("Square", "square"),
                          ("Sawtooth", "sawtooth"), ("Random noise", "random"),
                          ("Flicker", "flicker")]:
            ttk.Radiobutton(pattern_buttons, text=text, variable=self.pattern_type,
                            value=val, style='Dark.TRadiobutton').pack(side='left', padx=3)
        row += 1

        ttk.Label(settings_frame, text="Flicker frequency (Hz):").grid(row=row, column=0, sticky='w', pady=6)
        flick_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        flick_frame.grid(row=row, column=1, columnspan=3, sticky='we', padx=10)
        self.flick_scale = ttk.Scale(flick_frame, from_=MIN_FLICKER_FREQ, to=MAX_FLICKER_FREQ,
                                      orient='horizontal', variable=self.flicker_freq, length=250)
        self.flick_scale.pack(side='left')
        self.flick_entry = ttk.Entry(flick_frame, textvariable=self.flicker_freq, width=8)
        self.flick_entry.pack(side='left', padx=10)
        row += 1

        ttk.Label(settings_frame, text="Spatial frequency (cycles/deg):").grid(row=row, column=0, sticky='w', pady=6)
        sf_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        sf_frame.grid(row=row, column=1, columnspan=3, sticky='we', padx=10)
        self.sf_scale = ttk.Scale(sf_frame, from_=MIN_SPATIAL_FREQ, to=MAX_SPATIAL_FREQ,
                                   orient='horizontal', variable=self.spatial_freq, length=250)
        self.sf_scale.pack(side='left')
        self.sf_entry = ttk.Entry(sf_frame, textvariable=self.spatial_freq, width=8)
        self.sf_entry.pack(side='left', padx=10)
        row += 1

        ttk.Label(settings_frame, text="Contrast (%):").grid(row=row, column=0, sticky='w', pady=6)
        cont_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        cont_frame.grid(row=row, column=1, columnspan=3, sticky='we', padx=10)
        self.cont_scale = ttk.Scale(cont_frame, from_=0, to=100, orient='horizontal',
                                     variable=self.contrast, length=250)
        self.cont_scale.pack(side='left')
        self.cont_entry = ttk.Entry(cont_frame, textvariable=self.contrast, width=8)
        self.cont_entry.pack(side='left', padx=10)
        row += 1

        ttk.Label(settings_frame, text="Gamma:").grid(row=row, column=0, sticky='w', pady=6)
        gamma_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        gamma_frame.grid(row=row, column=1, columnspan=3, sticky='we', padx=10)
        self.gamma_scale = ttk.Scale(gamma_frame, from_=1.0, to=3.0, orient='horizontal',
                                      variable=self.gamma, length=250)
        self.gamma_scale.pack(side='left')
        self.gamma_entry = ttk.Entry(gamma_frame, textvariable=self.gamma, width=8)
        self.gamma_entry.pack(side='left', padx=10)
        row += 1

        ttk.Label(settings_frame, text="Velocity (deg/s):").grid(row=row, column=0, sticky='w', pady=6)
        vel_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        vel_frame.grid(row=row, column=1, columnspan=3, sticky='we', padx=10)
        self.vel_scale = ttk.Scale(vel_frame, from_=0, to=100, orient='horizontal',
                                    variable=self.velocity, length=250)
        self.vel_scale.pack(side='left')
        self.vel_entry = ttk.Entry(vel_frame, textvariable=self.velocity, width=8)
        self.vel_entry.pack(side='left', padx=10)
        row += 1

        ttk.Label(settings_frame, text="Direction:").grid(row=row, column=0, sticky='w', pady=6)
        dir_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        dir_frame.grid(row=row, column=1, columnspan=3, sticky='w', padx=10)
        ttk.Radiobutton(dir_frame, text="Left ◀", variable=self.direction, value=1,
                        style='Dark.TRadiobutton').pack(side='left', padx=10)
        ttk.Radiobutton(dir_frame, text="Right ▶", variable=self.direction, value=-1,
                        style='Dark.TRadiobutton').pack(side='left', padx=10)
        row += 1

        ttk.Label(settings_frame, text="Stimulus duration (s):").grid(row=row, column=0, sticky='w', pady=6)
        dur_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        dur_frame.grid(row=row, column=1, columnspan=3, sticky='we', padx=10)
        ttk.Entry(dur_frame, textvariable=self.duration, width=8).pack(side='left')
        row += 1

        ttk.Label(settings_frame, text="Stimulus color:").grid(row=row, column=0, sticky='w', pady=6)
        color_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        color_frame.grid(row=row, column=1, columnspan=3, sticky='w', padx=10)
        self.color_preview = tk.Canvas(color_frame, width=30, height=20, bg='#ffffff', highlightthickness=0)
        self.color_preview.pack(side='left')
        ttk.Button(color_frame, text="Choose", command=self.choose_color,
                   style='Dark.TButton').pack(side='left', padx=10)
        row += 1

        ttk.Label(settings_frame, text="Stimulus brightness (%):").grid(row=row, column=0, sticky='w', pady=6)
        bright_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        bright_frame.grid(row=row, column=1, columnspan=3, sticky='we', padx=10)
        self.bright_scale = ttk.Scale(bright_frame, from_=0, to=100, orient='horizontal',
                                       variable=self.stimulus_brightness, length=250)
        self.bright_scale.pack(side='left')
        self.bright_entry = ttk.Entry(bright_frame, textvariable=self.stimulus_brightness, width=8)
        self.bright_entry.pack(side='left', padx=10)
        row += 1

        btn_frame = ttk.Frame(settings_frame, style='Dark.TFrame')
        btn_frame.grid(row=row, column=0, columnspan=4, pady=10)
        ttk.Button(btn_frame, text="+ Add stimulus to list",
                   command=self.add_current_stimulus, style='Dark.TButton').pack(side='left', padx=5)
        ttk.Button(btn_frame, text="+ Add black screen",
                   command=self.add_black_screen, style='Dark.TButton').pack(side='left', padx=5)
        row += 1

        tests_frame = ttk.LabelFrame(scrollable_frame, text="Test Sequence (executed in order)", padding=5)
        tests_frame.pack(fill='both', expand=True, pady=5)

        list_buttons = ttk.Frame(tests_frame)
        list_buttons.pack(fill='x', pady=5)
        ttk.Button(list_buttons, text="Edit", command=self.edit_test,
                   style='Dark.TButton').pack(side='left', padx=5)
        ttk.Button(list_buttons, text="Delete", command=self.remove_test,
                   style='Dark.TButton').pack(side='left', padx=5)
        ttk.Button(list_buttons, text="Clear all", command=self.clear_tests,
                   style='Dark.TButton').pack(side='left', padx=5)

        self.test_listbox = tk.Listbox(tests_frame, bg='#1e2436', fg='#ffffff',
                                        selectbackground='#ff5e7c', selectforeground='#ffffff',
                                        font=('Consolas', 9))
        self.test_listbox.pack(side='left', fill='both', expand=True)
        scroll_list = ttk.Scrollbar(tests_frame, orient='vertical', command=self.test_listbox.yview)
        scroll_list.pack(side='right', fill='y')
        self.test_listbox.configure(yscrollcommand=scroll_list.set)

        run_frame = ttk.LabelFrame(scrollable_frame, text="Experiment Control", padding=8)
        run_frame.pack(fill='x', pady=5)

        ttk.Label(run_frame, text="Pre-series delay (s):").grid(row=0, column=0, sticky='w', pady=5)
        self.pre_delay_var = tk.DoubleVar(value=2.0)
        ttk.Entry(run_frame, textvariable=self.pre_delay_var, width=8).grid(row=0, column=1, sticky='w', padx=5)

        ttk.Label(run_frame, text="Video prefix:").grid(row=1, column=0, sticky='w', pady=5)
        self.prefix_var = tk.StringVar()
        ttk.Entry(run_frame, textvariable=self.prefix_var, width=15).grid(row=1, column=1, sticky='w', padx=5)

        ttk.Label(run_frame, text="Save directory:").grid(row=2, column=0, sticky='w', pady=5)
        self.save_dir_var = tk.StringVar(value="recordings")
        ttk.Entry(run_frame, textvariable=self.save_dir_var, width=15).grid(row=2, column=1, sticky='w', padx=5)
        ttk.Button(run_frame, text="Browse", command=self.choose_folder,
                   style='Dark.TButton').grid(row=2, column=2, padx=5)

        save_load_frame = ttk.Frame(run_frame)
        save_load_frame.grid(row=3, column=0, columnspan=3, pady=5)
        ttk.Button(save_load_frame, text="💾 Save Series", command=self.save_series,
                   style='Dark.TButton').pack(side='left', padx=5)
        ttk.Button(save_load_frame, text="📂 Load Series", command=self.load_series,
                   style='Dark.TButton').pack(side='left', padx=5)

        self.pause_btn = ttk.Button(run_frame, text="⏸ Pause", command=self.toggle_pause,
                                     style='Dark.TButton', state='disabled')
        self.pause_btn.grid(row=4, column=0, pady=5, padx=5)

        self.end_btn = ttk.Button(run_frame, text="⏹ End Session", command=self.end_session,
                                   style='Dark.TButton', state='disabled')
        self.end_btn.grid(row=4, column=1, pady=5, padx=5)

        self.start_btn = ttk.Button(run_frame, text="▶ START SERIES", command=self.start_series,
                                     style='Dark.TButton')
        self.start_btn.grid(row=4, column=2, pady=5, padx=5)

        self.status_var = tk.StringVar(value="✅ Ready")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief='flat',
                               anchor='w', background='#0f1219', foreground='#a0a8c0')
        status_bar.pack(side='bottom', fill='x', padx=15, pady=(0, 10))

    def choose_color(self):
        color = colorchooser.askcolor(initialcolor='#%02x%02x%02x' % self.color_rgb, title="Stimulus Color")
        if color[0]:
            self.color_rgb = tuple(int(c) for c in color[0])
            self.color_preview.config(bg='#%02x%02x%02x' % self.color_rgb)

    def add_current_stimulus(self):
        test = {
            'type': 'stimulus',
            'pattern_type': self.pattern_type.get(),
            'spatial_freq_cyc_deg': self.spatial_freq.get(),
            'flicker_freq_hz': self.flicker_freq.get(),
            'contrast': self.contrast.get() / 100.0,
            'gamma': self.gamma.get(),
            'velocity_deg_sec': self.velocity.get(),
            'direction': self.direction.get(),
            'duration': self.duration.get(),
            'color_rgb': self.color_rgb,
            'brightness': self.stimulus_brightness.get()
        }
        self.tests.append(test)
        self.update_test_listbox()

    def add_black_screen(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("Black Screen")
        dialog.configure(bg="#0f1219")
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(dialog, text="Duration (s):",
                  background="#0f1219", foreground="white").pack(padx=20, pady=10)
        dur_var = tk.DoubleVar(value=2.0)
        ttk.Entry(dialog, textvariable=dur_var, width=10).pack(padx=20, pady=5)

        def confirm():
            self.tests.append({'type': 'black_screen', 'duration': dur_var.get()})
            self.update_test_listbox()
            dialog.destroy()

        ttk.Button(dialog, text="OK", command=confirm, style='Dark.TButton').pack(pady=10)
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() - dialog.winfo_width()) // 2
        y = (dialog.winfo_screenheight() - dialog.winfo_height()) // 2
        dialog.geometry(f"+{x}+{y}")

    def save_series(self):
        if not self.tests:
            messagebox.showwarning("No Data", "Nothing to save. Add stimuli or black screens.")
            return
        filepath = filedialog.asksaveasfilename(defaultextension=".json",
                                                 filetypes=[("JSON files", "*.json")])
        if filepath:
            try:
                serializable_tests = []
                for t in self.tests:
                    t_copy = t.copy()
                    if 'color_rgb' in t_copy:
                        t_copy['color_rgb'] = list(t_copy['color_rgb'])
                    serializable_tests.append(t_copy)
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(serializable_tests, f, indent=2, ensure_ascii=False)
                self.status_var.set(f"Series saved: {os.path.basename(filepath)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save: {e}")

    def load_series(self):
        filepath = filedialog.askopenfilename(filetypes=[("JSON files", "*.json")])
        if filepath:
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                self.tests = []
                for t in loaded:
                    if 'color_rgb' in t:
                        t['color_rgb'] = tuple(t['color_rgb'])
                    if t.get('type') == 'stimulus' and 'flicker_freq_hz' not in t:
                        t['flicker_freq_hz'] = DEFAULT_FLICKER_FREQ
                    self.tests.append(t)
                self.update_test_listbox()
                self.status_var.set(f"Series loaded: {os.path.basename(filepath)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load: {e}")

    def edit_test(self):
        idx = self.test_listbox.curselection()
        if not idx:
            messagebox.showinfo("No Selection", "Select an item to edit")
            return
        idx = idx[0]
        item = self.tests[idx]
        if item['type'] == 'stimulus':
            self._edit_stimulus(idx, item)
        else:
            self._edit_black_screen(idx, item)

    def _edit_stimulus(self, idx, test):
        dialog = tk.Toplevel(self.root)
        dialog.title("Edit Stimulus")
        dialog.configure(bg="#0f1219")
        dialog.transient(self.root)
        dialog.grab_set()
        pattern_map = {"Sinusoidal": "sinusoidal", "Square": "square",
                       "Sawtooth": "sawtooth", "Random noise": "random",
                       "Flicker": "flicker"}
        pattern_rev = {v: k for k, v in pattern_map.items()}
        pattern_var = tk.StringVar(value=pattern_rev.get(test['pattern_type'], "Sinusoidal"))
        sf = tk.DoubleVar(value=test['spatial_freq_cyc_deg'])
        ff = tk.DoubleVar(value=test.get('flicker_freq_hz', DEFAULT_FLICKER_FREQ))
        cont = tk.IntVar(value=int(test['contrast'] * 100))
        gamma = tk.DoubleVar(value=test['gamma'])
        vel = tk.DoubleVar(value=test['velocity_deg_sec'])
        direc = tk.IntVar(value=test['direction'])
        dur = tk.DoubleVar(value=test['duration'])
        color_rgb = test['color_rgb']
        brightness = tk.IntVar(value=test.get('brightness', 100))

        row = 0
        ttk.Label(dialog, text="Type:", background="#0f1219", foreground="white").grid(
            row=row, column=0, padx=10, pady=5, sticky='e')
        ttk.Combobox(dialog, textvariable=pattern_var, values=list(pattern_map.keys()),
                     state='readonly', width=20).grid(row=row, column=1, padx=10, pady=5, sticky='w')
        row += 1
        for label, var in [("Flicker frequency (Hz):", ff),
                            ("Spatial frequency (cyc/deg):", sf),
                            ("Contrast (%):", cont),
                            ("Gamma:", gamma),
                            ("Velocity (deg/s):", vel),
                            ("Duration (s):", dur),
                            ("Brightness (%):", brightness)]:
            ttk.Label(dialog, text=label, background="#0f1219", foreground="white").grid(
                row=row, column=0, padx=10, pady=5, sticky='e')
            ttk.Entry(dialog, textvariable=var, width=10).grid(row=row, column=1, padx=10, pady=5, sticky='w')
            row += 1

        ttk.Label(dialog, text="Direction:", background="#0f1219", foreground="white").grid(
            row=row, column=0, padx=10, pady=5, sticky='e')
        dir_frame = ttk.Frame(dialog)
        dir_frame.grid(row=row, column=1, padx=10, pady=5, sticky='w')
        ttk.Radiobutton(dir_frame, text="Left", variable=direc, value=1,
                        style='Dark.TRadiobutton').pack(side='left', padx=5)
        ttk.Radiobutton(dir_frame, text="Right", variable=direc, value=-1,
                        style='Dark.TRadiobutton').pack(side='left', padx=5)
        row += 1

        def save():
            nonlocal color_rgb
            test.update({
                'pattern_type': pattern_map[pattern_var.get()],
                'spatial_freq_cyc_deg': sf.get(),
                'flicker_freq_hz': ff.get(),
                'contrast': cont.get() / 100.0,
                'gamma': gamma.get(),
                'velocity_deg_sec': vel.get(),
                'direction': direc.get(),
                'duration': dur.get(),
                'color_rgb': color_rgb,
                'brightness': brightness.get()
            })
            self.update_test_listbox()
            dialog.destroy()

        ttk.Button(dialog, text="OK", command=save, style='Dark.TButton').grid(
            row=row, column=0, columnspan=2, pady=15)
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() - dialog.winfo_width()) // 2
        y = (dialog.winfo_screenheight() - dialog.winfo_height()) // 2
        dialog.geometry(f"+{x}+{y}")

    def _edit_black_screen(self, idx, item):
        dialog = tk.Toplevel(self.root)
        dialog.title("Edit Black Screen")
        dialog.configure(bg="#0f1219")
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(dialog, text="Duration (s):",
                  background="#0f1219", foreground="white").pack(padx=20, pady=10)
        dur_var = tk.DoubleVar(value=item['duration'])
        ttk.Entry(dialog, textvariable=dur_var, width=10).pack(padx=20, pady=5)

        def save():
            item['duration'] = dur_var.get()
            self.update_test_listbox()
            dialog.destroy()

        ttk.Button(dialog, text="OK", command=save, style='Dark.TButton').pack(pady=10)
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() - dialog.winfo_width()) // 2
        y = (dialog.winfo_screenheight() - dialog.winfo_height()) // 2
        dialog.geometry(f"+{x}+{y}")

    def remove_test(self):
        idx = self.test_listbox.curselection()
        if idx:
            self.tests.pop(idx[0])
            self.update_test_listbox()

    def clear_tests(self):
        self.tests.clear()
        self.update_test_listbox()

    def update_test_listbox(self):
        self.test_listbox.delete(0, tk.END)
        for i, item in enumerate(self.tests):
            if item['type'] == 'stimulus':
                dir_str = "←" if item['direction'] == 1 else "→"
                type_short = {"sinusoidal": "sin", "square": "sqr",
                              "sawtooth": "saw", "random": "rnd",
                              "flicker": "flk"}.get(
                    item['pattern_type'], item['pattern_type'][:3])
                brightness = item.get('brightness', 100)
                if item['pattern_type'] == 'flicker':
                    ff = item.get('flicker_freq_hz', DEFAULT_FLICKER_FREQ)
                    desc = (f"{i+1:2d}. {type_short} {ff:.1f}Hz "
                            f"{item['duration']:.1f}s bright:{brightness}%")
                else:
                    desc = (f"{i+1:2d}. {type_short} {item['spatial_freq_cyc_deg']:.2f} cyc/° "
                            f"{item['velocity_deg_sec']:.0f}°/s {item['duration']:.1f}s {dir_str} "
                            f"bright:{brightness}%")
            else:
                desc = f"{i+1:2d}. Black screen {item['duration']:.1f}s"
            self.test_listbox.insert(tk.END, desc)

    def choose_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.save_dir_var.set(folder)

    def toggle_pause(self):
        if self.paused:
            self.paused = False
            self.pause_btn.config(text="⏸ Pause")
            self.status_var.set("Resuming...")
        else:
            self.display_queue.put(("STOP",))
            self.camera_queue.put(("STOP_RECORDING",))
            self.paused = True
            self.pause_btn.config(text="▶ Resume")
            self.status_var.set("Paused. Click 'Resume' to restart the stimulus.")

    def start_series(self):
        if not self.tests:
            messagebox.showwarning("No Tests", "Add at least one item")
            return
        if self.series_thread is not None and self.series_thread.is_alive():
            return
        self.stop_requested.clear()
        self.paused = False
        self.pending_restart_item = None
        self.start_btn.config(state='disabled')
        self.pause_btn.config(text="⏸ Pause", state='normal')
        self.end_btn.config(state='normal')
        self.status_var.set("Starting series...")

        args = (self.save_dir_var.get(), self.prefix_var.get(),
                self.pre_delay_var.get(), [dict(t) for t in self.tests])
        self.series_thread = threading.Thread(target=self.run_series_corrected, args=args, daemon=True)
        self.series_thread.start()

    def end_session(self):
        if not messagebox.askyesno(
                "End Session",
                "Stop the current series?\nAlready recorded files and log.txt will be saved.",
                parent=self.root):
            return
        self.stop_requested.set()
        self.paused = False
        self.end_btn.config(state='disabled')
        self.pause_btn.config(state='disabled')
        self.display_queue.put(("STOP",))
        self.camera_queue.put(("STOP_RECORDING",))
        self.status_var.set("Ending session...")

    def _on_session_finished(self, status):
        self.paused = False
        self.pending_restart_item = None
        self.pause_btn.config(text="⏸ Pause", state='disabled')
        self.end_btn.config(state='disabled')
        self.start_btn.config(state='normal')
        self.status_var.set(status)

    def _ui(self, func, *args):
        self.ui_queue.put((func, args))

    def _poll_ui(self):
        try:
            while True:
                func, args = self.ui_queue.get_nowait()
                func(*args)
        except queue.Empty:
            pass
        self.root.after(50, self._poll_ui)

    def _sleep_interruptible(self, seconds, stop):
        end = time.time() + seconds
        while True:
            if stop.is_set():
                return False
            remaining = end - time.time()
            if remaining <= 0:
                return True
            time.sleep(min(0.05, remaining))

    def run_series_corrected(self, save_dir, prefix, pre_delay, tests):
        stop = self.stop_requested
        final_status = "✅ Series completed"

        try:
            self.original_brightness = sbc.get_brightness()[0]
        except Exception:
            self.original_brightness = None

        try:
            if pre_delay > 0:
                self._ui(self.status_var.set, f"Pre-stimulus black screen: {pre_delay} s")
                self.set_brightness(0)
                self._sleep_interruptible(pre_delay, stop)

            log_path = os.path.join(save_dir, "log.txt")
            os.makedirs(save_dir, exist_ok=True)

            stim_total = len([t for t in tests if t['type'] == 'stimulus'])
            stim_counter = 0
            i = 0
            while i < len(tests) and not stop.is_set():
                item = tests[i]

                if item['type'] == 'stimulus':
                    stim_counter += 1
                    if self.pending_restart_item is not None:
                        item = self.pending_restart_item
                        self.pending_restart_item = None

                    brightness = item.get('brightness', 100)
                    self.set_brightness(brightness)

                    dir_str = "left" if item['direction'] == 1 else "right"
                    freq_str = f"{item['spatial_freq_cyc_deg']:.3f}".replace('.', '_')
                    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    video_filename = f"{prefix}_stim{stim_counter:03d}_{freq_str}_{dir_str}_{timestamp}.avi"
                    video_path = os.path.join(save_dir, video_filename)

                    self._ui(self.status_var.set,
                             f"Stimulus {stim_counter}/{stim_total} (bright {brightness}%)")

                    self.camera_queue.put(("START_RECORDING", video_path))
                    if not self._sleep_interruptible(0.3, stop):
                        break

                    params = {
                        'spatial_freq_cyc_deg': item['spatial_freq_cyc_deg'],
                        'flicker_freq_hz': item.get('flicker_freq_hz', DEFAULT_FLICKER_FREQ),
                        'contrast': item['contrast'],
                        'gamma': item['gamma'],
                        'velocity_deg_sec': item['velocity_deg_sec'],
                        'direction': item['direction'],
                        'pattern_type': item['pattern_type'],
                        'color_rgb': item['color_rgb']
                    }
                    self.display_queue.put(("START", params))

                    start_time = time.time()
                    paused_here = False
                    while time.time() - start_time < item['duration']:
                        if stop.is_set():
                            break
                        if self.paused:
                            self.display_queue.put(("STOP",))
                            self.camera_queue.put(("STOP_RECORDING",))
                            self.pending_restart_item = item.copy()
                            self._ui(self.status_var.set,
                                     "Paused. Click 'Resume' to restart the stimulus.")
                            while self.paused and not stop.is_set():
                                time.sleep(0.1)
                            paused_here = True
                            break
                        time.sleep(0.1)

                    if stop.is_set():
                        break
                    if paused_here:
                        continue

                    self.display_queue.put(("STOP",))
                    self.camera_queue.put(("STOP_RECORDING",))
                    time.sleep(0.2)

                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(
                            f"{datetime.datetime.now().isoformat()} | "
                            f"Stimulus {stim_counter}: type={item['pattern_type']}, "
                            f"freq={item['spatial_freq_cyc_deg']:.3f}, "
                            f"flicker_freq={item.get('flicker_freq_hz', DEFAULT_FLICKER_FREQ):.1f}Hz, "
                            f"velocity={item['velocity_deg_sec']:.1f}, "
                            f"direction={'left' if item['direction'] == 1 else 'right'}, "
                            f"contrast={item['contrast'] * 100:.0f}%, gamma={item['gamma']:.2f}, "
                            f"dur={item['duration']}s, brightness={brightness}%, "
                            f"fps={self.real_fps:.1f}, video={video_filename}\n"
                        )
                    i += 1

                else:
                    self.set_brightness(0)
                    video_filename = f"{prefix}_black_{i+1:03d}.avi"
                    video_path = os.path.join(save_dir, video_filename)

                    self._ui(self.status_var.set,
                             f"Black screen {i+1}/{len(tests)}: {item['duration']} s")
                    self.camera_queue.put(("START_RECORDING", video_path))
                    completed = (self._sleep_interruptible(0.3, stop)
                                 and self._sleep_interruptible(item['duration'], stop))
                    self.camera_queue.put(("STOP_RECORDING",))
                    if not completed:
                        break
                    time.sleep(0.2)

                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(
                            f"{datetime.datetime.now().isoformat()} | "
                            f"Black screen: duration={item['duration']}s, "
                            f"fps={self.real_fps:.1f}, video={video_filename}\n"
                        )
                    i += 1

                time.sleep(0.1)

            if stop.is_set():
                final_status = "⏹ Session ended. You can start a new series."
        except Exception as e:
            final_status = f"Series error: {e}"
        finally:
            self.display_queue.put(("STOP",))
            self.camera_queue.put(("STOP_RECORDING",))
            if self.original_brightness is not None:
                self.set_brightness(self.original_brightness)
            self._ui(self._on_session_finished, final_status)

    run_series = run_series_corrected

    def update_preview_loop(self):
        w = self.preview_canvas.winfo_width()
        h = self.preview_canvas.winfo_height()
        if w > 10 and h > 10:
            spatial_freq = self.spatial_freq.get()
            contrast = self.contrast.get() / 100.0
            gamma = self.gamma.get()
            vel_deg_sec = self.velocity.get() * self.direction.get()
            pattern_type = self.pattern_type.get()
            color_rgb = self.color_rgb
            brightness = self.stimulus_brightness.get() / 100.0
            dt = 0.05

            if pattern_type == 'flicker':
                freq_hz = max(0.01, self.flicker_freq.get())
                self._preview_time += dt
                cycle_phase = (self._preview_time * freq_hz) % 1.0
                intensity = contrast if cycle_phase < 0.5 else 0.0
                img_array = generate_uniform_frame(w, h, intensity, gamma, color_rgb)
                img_array = (img_array * brightness).astype(np.uint8)
            else:
                period_px = spatial_freq_to_period_px(spatial_freq, self.screen_width_deg, w)
                if period_px < 2:
                    period_px = 2
                vel_px_sec = (vel_deg_sec / self.screen_width_deg) * w
                self._preview_phase += vel_px_sec * dt
                if period_px > 0:
                    self._preview_phase %= period_px
                else:
                    self._preview_phase = 0.0
                img_array = generate_grating_frame(w, h, period_px, self._preview_phase,
                                                   contrast, gamma, color_rgb, pattern_type)
                img_array = (img_array * brightness).astype(np.uint8)

            img = Image.fromarray(img_array)
            self.preview_img = ImageTk.PhotoImage(img)
            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(0, 0, anchor='nw', image=self.preview_img)
        self.root.after(50, self.update_preview_loop)

    def process_video(self):
        try:
            while True:
                msg = self.video_queue.get_nowait()
                if msg[0] == "FRAME":
                    _, img_bytes, w, h = msg
                    img = Image.frombytes('RGB', (w, h), img_bytes)
                    canvas_w = self.cam_canvas.winfo_width()
                    canvas_h = self.cam_canvas.winfo_height()
                    if canvas_w > 10 and canvas_h > 10:
                        img.thumbnail((canvas_w, canvas_h), Image.Resampling.LANCZOS)
                        img_w, img_h = img.size
                        x = (canvas_w - img_w) // 2
                        y = (canvas_h - img_h) // 2
                        self.cam_canvas.delete("all")
                        self.cam_img = ImageTk.PhotoImage(img)
                        self.cam_canvas.create_image(x, y, anchor='nw', image=self.cam_img)
                elif msg[0] == "FILENAME":
                    _, fname = msg
                    self.status_var.set(f"Recording: {fname}")
                elif msg[0] == "FPS":
                    _, fps_value = msg
                    self.real_fps = float(fps_value)
                    print(f"[Main] Camera FPS: {self.real_fps:.1f}")
                elif msg[0] == "STOP":
                    self.status_var.set("Recording stopped")
        except queue.Empty:
            pass
        self.root.after(50, self.process_video)

    def on_close(self):
        self.stop_requested.set()
        if self.original_brightness is not None:
            self.set_brightness(self.original_brightness)
        self.display_queue.put(("QUIT",))
        self.camera_queue.put(("QUIT",))
        time.sleep(0.5)
        self.display_proc.terminate()
        self.camera_proc.terminate()
        self.display_proc.join()
        self.camera_proc.join()
        self.root.destroy()

    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    mp.freeze_support()
    app = ModernMainWindow()
    app.run()