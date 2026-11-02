"""Tkinter workbench; the main thread handles only widgets, images, and validated playback."""

import math
import os
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageDraw, ImageTk

from avp.gui_jobs import JobController
from avp.tk_runtime import configure_tk_runtime
from avp.devices import DEVICE_CHOICES
from avp.common import IMG_H, IMG_W, SCALE, MARGIN, VIEW_X_MIN, DT_OP, MAX_OPS, MAX_BAYS

ROOT = Path(__file__).resolve().parents[2]
BG, WHITE, INK, MUTED, ACCENT = '#f2f5f7', '#ffffff', '#172d3d', '#647787', '#246786'


class App(tk.Tk):
    def __init__(self):
        configure_tk_runtime()
        super().__init__()
        self.title('Park2D · Parking Workbench')
        self.geometry('1280x860')
        self.minsize(1080, 740)
        self.configure(background=BG)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.controller = JobController()
        self.action = self.config_snapshot = None
        self.final_received = False
        self.closing = False
        self.close_started = None
        self.buttons = []
        self.forms = {}
        self.last_output = None
        self.preview_image = self.tk_image = None
        self.active_vehicle = self.active_state = None
        self.route = self.play_states = None
        self.play_index = 0
        self.animation_id = 0
        self.playing = self.paused = False
        self.curve_phase, self.curve_points = None, []
        self.curve_history = {}
        self.demo_energy_records = {}
        self.demo_config = {}
        self.demo_total_energy_kJ = 0.
        self.demo_successes = 0
        self._styles()
        self._build()
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.bind('<space>', lambda event: self.toggle_pause())
        self.after(60, self._poll)

    def _styles(self):
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('.', font=('Segoe UI', 10), background=BG, foreground=INK)
        style.configure('TFrame', background=BG)
        style.configure('White.TFrame', background=WHITE)
        style.configure('TNotebook', background=BG, borderwidth=0)
        style.configure('TNotebook.Tab', padding=(13, 9))
        style.map('TNotebook.Tab', background=[('selected', WHITE)], foreground=[('selected', ACCENT)])
        style.configure('TButton', padding=(10, 7))
        style.configure('Accent.TButton', foreground=WHITE, background=ACCENT, padding=(15, 8))
        style.map('Accent.TButton', background=[('active', '#1c526b'), ('disabled', '#9aabb4')])
        style.configure('Title.TLabel', font=('Segoe UI', 22, 'bold'))
        style.configure('Heading.TLabel', font=('Segoe UI', 14, 'bold'))
        style.configure('Muted.TLabel', foreground=MUTED)
        style.configure('White.TLabel', background=WHITE)
        style.configure('WhiteHeading.TLabel', background=WHITE, font=('Segoe UI', 13, 'bold'))
        self._checkbox_style(style)

    def _checkbox_style(self, style):
        # Use an explicit tick instead of the clam theme's cross, retaining native checkbox behavior.
        size = max(16, round(12 * float(self.tk.call('tk', 'scaling'))))
        self._checkbox_images = {}
        for state in ('normal', 'active', 'disabled'):
            for selected in (False, True):
                muted = state == 'disabled'
                color = '#aab4bb' if muted else ('#1c526b' if state == 'active' else ACCENT)
                picture = Image.new('RGBA', (64, 64))
                draw = ImageDraw.Draw(picture)
                draw.rounded_rectangle((4, 4, 59, 59), radius=8,
                                       fill=color if selected else ('#e8ecef' if muted else WHITE),
                                       outline=color if selected else ('#b8c1c7' if muted else '#7f8d96'), width=4)
                if selected:
                    draw.line(((16, 32), (27, 43), (48, 21)), fill=WHITE, width=8, joint='curve')
                self._checkbox_images[state, selected] = ImageTk.PhotoImage(
                    picture.resize((size, size), Image.Resampling.LANCZOS), master=self)
        images = self._checkbox_images
        style.element_create('Tick.indicator', 'image', images['normal', False],
                             ('disabled', 'selected', images['disabled', True]),
                             ('disabled', images['disabled', False]),
                             ('active', 'selected', images['active', True]),
                             ('selected', images['normal', True]),
                             ('active', images['active', False]), width=size + 6, sticky='w')
        style.layout('TCheckbutton', [('Checkbutton.padding', {'sticky': 'nswe', 'children': [
            ('Tick.indicator', {'side': 'left', 'sticky': 'w'}),
            ('Checkbutton.focus', {'side': 'left', 'sticky': 'w', 'children': [
                ('Checkbutton.label', {'sticky': 'nswe'})]})]})])
        style.configure('TCheckbutton', padding=(0, 2))

    def _build(self):
        header = ttk.Frame(self, padding=(22, 15, 22, 10))
        header.grid(row=0, column=0, sticky='ew')
        ttk.Label(header, text='Park2D', style='Title.TLabel').pack(side='left')
        ttk.Label(header, text='Parking Workbench  /  Data · Training · Demo', style='Muted.TLabel').pack(side='left', padx=22)
        ttk.Label(header, text='Driving predicts reachability; selection optimizes energy', style='Muted.TLabel').pack(side='right')
        body = ttk.Panedwindow(self, orient='horizontal')
        body.grid(row=1, column=0, sticky='nsew', padx=18)
        left = ttk.Frame(body)
        right = ttk.Frame(body, style='White.TFrame', padding=12)
        body.add(left, weight=1)
        body.add(right, weight=1)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=3, minsize=180)
        right.rowconfigure(1, weight=2, minsize=240)
        preview = ttk.Frame(right, style='White.TFrame')
        preview.grid(row=0, column=0, sticky='nsew')
        preview.columnconfigure(0, weight=1)
        preview.rowconfigure(2, weight=1, minsize=60)
        statistics = ttk.Frame(right, style='White.TFrame')
        statistics.grid(row=1, column=0, sticky='nsew')
        statistics.columnconfigure(0, weight=1)
        statistics.rowconfigure(0, weight=1)
        self.notebook = ttk.Notebook(left)
        self.notebook.pack(fill='both', expand=True, padx=(0, 12))
        self._motion_form()
        self._scenes_form()
        self._drive_form()
        self._selection_form()
        self._demo_form()
        title = ttk.Frame(preview, style='White.TFrame')
        title.grid(row=0, column=0, sticky='ew')
        ttk.Label(title, text='Scene preview', style='WhiteHeading.TLabel').pack(side='left')
        self.scene_caption = tk.StringVar(value='Generate data, inspect a dataset, or start a demo')
        caption = ttk.Label(preview, textvariable=self.scene_caption, style='White.TLabel', wraplength=580)
        caption.grid(row=1, column=0, sticky='w', pady=(6, 8))
        self.scene_canvas = tk.Canvas(preview, background='#e6ecef', highlightthickness=0, height=250)
        self.scene_canvas.grid(row=2, column=0, sticky='nsew')
        self.scene_canvas.bind('<Configure>', lambda event: self.draw_scene())
        self.car_info = tk.StringVar(value='Vehicle parameters: —')
        car_label = ttk.Label(preview, textvariable=self.car_info, style='White.TLabel', wraplength=580)
        car_label.grid(row=3, column=0, sticky='w', pady=(8, 6))
        self.split_info = tk.StringVar(value='Validation is grouped by parking lot and runs after each epoch')
        split_label = ttk.Label(preview, textvariable=self.split_info, style='White.TLabel', wraplength=580)
        split_label.grid(row=4, column=0, sticky='w')
        self.training_panel = ttk.Frame(statistics, style='White.TFrame')
        self.training_panel.grid(row=0, column=0, sticky='nsew')
        self.training_panel.columnconfigure(0, weight=1)
        self.training_panel.rowconfigure(2, weight=1, minsize=96)
        self.metric_info = tk.StringVar(value='Training curves')
        ttk.Label(self.training_panel, textvariable=self.metric_info, style='WhiteHeading.TLabel').grid(row=0, column=0, sticky='w', pady=(12, 4))
        curve_toolbar = ttk.Frame(self.training_panel, style='White.TFrame')
        curve_toolbar.grid(row=1, column=0, sticky='ew')
        ttk.Label(curve_toolbar, text='Metric stage', style='White.TLabel').pack(side='left')
        self.curve_choice = tk.StringVar()
        self.curve_picker = ttk.Combobox(curve_toolbar, textvariable=self.curve_choice,
                                         state='readonly', width=24)
        self.curve_picker.pack(side='left', padx=8)
        self.curve_picker.bind('<<ComboboxSelected>>', self._select_curve_phase)
        self.curve = tk.Canvas(self.training_panel, height=200, background=WHITE, highlightthickness=0)
        self.curve.grid(row=2, column=0, sticky='nsew')
        self.curve.bind('<Configure>', lambda event: self.draw_curve())
        self.energy_panel = ttk.Frame(statistics, style='White.TFrame')
        self.energy_panel.columnconfigure(0, weight=1)
        self.energy_panel.rowconfigure(2, weight=1, minsize=70)
        energy_heading = ttk.Frame(self.energy_panel, style='White.TFrame')
        energy_heading.grid(row=0, column=0, sticky='ew', pady=(8, 4))
        ttk.Label(energy_heading, text='Demo energy', style='WhiteHeading.TLabel').pack(side='left')
        self.energy_export_button = ttk.Button(energy_heading, text='Export report', command=self.export_energy, state='disabled')
        self.energy_export_button.pack(side='right')
        self.demo_energy_info = tk.StringVar(value='Total parked energy: 0.000 kJ (0.000000 Wh) | Parked: 0')
        energy_label = ttk.Label(self.energy_panel, textvariable=self.demo_energy_info, style='White.TLabel', wraplength=480)
        energy_label.grid(row=1, column=0, sticky='w', pady=(0, 5))
        table_frame = ttk.Frame(self.energy_panel, style='White.TFrame')
        table_frame.grid(row=2, column=0, sticky='nsew')
        self.energy_table = ttk.Treeview(table_frame, columns=('vehicle', 'bay', 'status', 'energy'),
                                         show='headings', height=5)
        for key, title, width in (('vehicle', 'Vehicle', 65), ('bay', 'Bay', 45),
                                   ('status', 'Status', 145), ('energy', 'Energy (kJ)', 110)):
            self.energy_table.heading(key, text=title)
            self.energy_table.column(key, width=width, minwidth=40, anchor='e' if key == 'energy' else 'center')
        self.energy_table.pack(side='left', fill='both', expand=True)
        scroll = ttk.Scrollbar(table_frame, orient='vertical', command=self.energy_table.yview)
        scroll.pack(side='right', fill='y')
        self.energy_table.configure(yscrollcommand=scroll.set)
        energy_note = ttk.Label(self.energy_panel, text='Totals include completed parking only. Playing rows show planned energy.',
                                style='White.TLabel', foreground=MUTED, wraplength=480)
        energy_note.grid(row=3, column=0, sticky='w', pady=(5, 0))
        def resize_labels(event):
            for label in (caption, car_label, split_label, energy_label, energy_note):
                label.configure(wraplength=max(180, event.width - 24))
        right.bind('<Configure>', resize_labels)
        footer = ttk.Frame(self, padding=(20, 12, 20, 5))
        footer.grid(row=2, column=0, sticky='ew')
        self.status = tk.StringVar(value='Ready · Generate data, then train; the expert demo needs no weights')
        ttk.Label(footer, textvariable=self.status, wraplength=850).pack(side='left', fill='x', expand=True)
        self.stop_button = ttk.Button(footer, text='Stop safely', command=self.cancel, state='disabled')
        self.stop_button.pack(side='right')
        self.progress = ttk.Progressbar(self, mode='determinate', maximum=100)
        self.progress.grid(row=3, column=0, sticky='ew', padx=20, pady=(2, 7))
        logs = ttk.Frame(self, padding=(20, 0, 20, 12))
        logs.grid(row=4, column=0, sticky='ew')
        ttk.Label(logs, text='Activity log', style='Muted.TLabel').pack(anchor='w')
        self.log = tk.Text(logs, height=5, font=('Consolas', 9), background='#edf1f4', foreground=INK,
                           relief='flat', wrap='word', state='disabled')
        self.log.pack(fill='x', pady=(3, 0))

    def form(self, key, title, description):
        outer = ttk.Frame(self.notebook)
        tab_titles = {'motion': 'Motion data', 'scenes': 'Scenes', 'drive': 'Driving',
                      'selection': 'Selection', 'demo': 'Demo'}
        self.notebook.add(outer, text=tab_titles[key])
        canvas = tk.Canvas(outer, background=BG, highlightthickness=0, width=505)
        scrollbar = ttk.Scrollbar(outer, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        frame = ttk.Frame(canvas, padding=14)
        window = canvas.create_window(0, 0, window=frame, anchor='nw')
        frame.bind('<Configure>', lambda event: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda event: canvas.itemconfigure(window, width=event.width))
        def scroll(event):
            if (self.notebook.select() == str(outer) and str(event.widget).startswith(str(outer))
                    and event.widget.winfo_class() != 'TCombobox'):
                canvas.yview_scroll(-int(event.delta/120), 'units')
        self.bind('<MouseWheel>', scroll, add='+')
        ttk.Label(frame, text=title, style='Heading.TLabel').grid(row=0, column=0, columnspan=3, sticky='w')
        ttk.Label(frame, text=description, style='Muted.TLabel', wraplength=470).grid(
            row=1, column=0, columnspan=3, sticky='w', pady=(6, 12))
        frame.columnconfigure(1, weight=1)
        form = {'frame': frame, 'row': 2, 'vars': {}, 'controls': {}}
        self.forms[key] = form
        return form

    def field(self, form, key, label, value='', *, choices=None, browse=None):
        row, frame = form['row'], form['frame']
        variable = tk.StringVar(value=str(value))
        form['vars'][key] = variable
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', pady=5, padx=(0, 9))
        if choices:
            control = ttk.Combobox(frame, textvariable=variable, values=choices, state='readonly', width=28)
        else:
            control = ttk.Entry(frame, textvariable=variable, width=31)
        control.grid(row=row, column=1, sticky='ew', pady=5)
        form['controls'][key] = control
        if browse:
            def choose():
                path = filedialog.askdirectory(parent=self) if browse == 'dir' else filedialog.askopenfilename(
                    parent=self, filetypes=[('Model weights', '*.pt'), ('All files', '*.*')])
                if path:
                    variable.set(path)
            button = ttk.Button(frame, text='Browse', width=5, command=choose)
            button.grid(row=row, column=2, padx=(5, 0))
        form['row'] += 1
        return variable

    def checkbox(self, form, key, label, default=False):
        variable = tk.BooleanVar(value=default)
        form['vars'][key] = variable
        ttk.Checkbutton(form['frame'], text=label, variable=variable).grid(
            row=form['row'], column=0, columnspan=3, sticky='w', pady=5)
        form['row'] += 1
        return variable

    def actions(self, form, key, label, *, preview=False, inspect=None):
        frame = ttk.Frame(form['frame'])
        frame.grid(row=form['row'], column=0, columnspan=3, sticky='ew', pady=(13, 5))
        button = ttk.Button(frame, text=label, style='Accent.TButton', command=lambda: self.start_form(key))
        button.pack(side='left')
        self.buttons.append(button)
        if preview:
            button = ttk.Button(frame, text='Preview scene', command=lambda: self.preview(key))
            button.pack(side='left', padx=7); self.buttons.append(button)
        if inspect:
            button = ttk.Button(frame, text='Inspect dataset', command=lambda: self.inspect(key, inspect))
            button.pack(side='left', padx=7); self.buttons.append(button)
        ttk.Button(frame, text='Open output', command=self.open_output).pack(side='right')
        form['row'] += 1

    def _motion_form(self):
        f = self.form('motion', 'Motion data', 'Generate target-marked overhead images, vehicle parameters, and expert trajectories. Other bays may be occupied. Existing samples are retained.')
        for key, label, value in [('count', 'Successful samples', 4000), ('save_batch', 'Rows per save', 32),
                                  ('workers', 'Worker processes', 2), ('seed', 'Starting seed', 0)]:
            self.field(f, key, label, value)
        self.field(f, 'dataset_root', 'Dataset output', ROOT/'training_datasets', browse='dir')
        self.field(f, 'resume', 'Resume directory', '', browse='dir')
        self.actions(f, 'motion', 'Generate motion data', preview=True)

    def _scenes_form(self):
        f = self.form('scenes', 'Selection scenes', 'Save scenes without a target first, then compute energy with the chosen teacher. Vehicles sharing a lot stay in one training or validation group.')
        for key, label, value in [('count', 'Parking lots', 1000), ('vehicles', 'Vehicles per lot', 3),
                                  ('save_batch', 'Rows per save', 16), ('seed', 'Starting seed', 1000000)]:
            self.field(f, key, label, value)
        hint = tk.StringVar()
        def update_hint(*args):
            try:
                lots, cars = int(f['vars']['count'].get()), int(f['vars']['vehicles'].get())
                hint.set(f'{lots * cars} rows from {lots} distinct layouts. Prefer more lots over many cars per lot.')
            except ValueError:
                hint.set('Choose positive lot and vehicle counts.')
        for key in ('count', 'vehicles'):
            f['vars'][key].trace_add('write', update_hint)
        update_hint()
        ttk.Label(f['frame'], textvariable=hint, style='Muted.TLabel', wraplength=460).grid(
            row=f['row'], column=0, columnspan=3, sticky='w', pady=5)
        f['row'] += 1
        self.field(f, 'dataset_root', 'Scene output', ROOT/'training_datasets', browse='dir')
        self.field(f, 'resume', 'Resume directory', '', browse='dir')
        self.actions(f, 'scenes', 'Generate scenes', preview=True)

    def _drive_form(self):
        f = self.form('drive', 'Train driving', 'Finish Motion pretraining before PPO with raw scenes. PPO uses linear energy rewards, visits new training rows across epochs, and validates on fixed held-out lots. Best must pass success and matched-target energy gates. Recalibrate Reachability after PPO.')
        self.field(f, 'stage', 'Training stage', 'Motion + reachability', choices=['Motion + reachability', 'Motion only', 'PPO energy only', 'Reachability only'])
        self.checkbox(f, 'load_weights', 'Load driving weights (otherwise train motion from scratch)')
        self.field(f, 'weights', 'Driving weights', '', browse='file')
        self.field(f, 'motion_dataset', 'Motion dataset', '', browse='dir')
        self.field(f, 'reach_dataset', 'Reachability scenes / labels', '', browse='dir')
        self.field(f, 'ppo_dataset', 'PPO raw scenes', '', browse='dir')
        self.field(f, 'epochs', 'Motion epochs', 30)
        self.field(f, 'reach_epochs', 'Reachability epochs', 5)
        self.field(f, 'batch_size', 'Motion batch size', 16)
        self.field(f, 'reach_batch', 'Reachability batch size', 128)
        for key, label, value in [('ppo_epochs', 'PPO epochs', 10), ('ppo_episodes', 'PPO episodes / epoch', 128),
                                  ('ppo_updates', 'PPO passes / rollout', 4), ('ppo_batch', 'PPO trajectory batch', 2),
                                  ('ppo_validation', 'PPO validation episodes', 64), ('ppo_rollout_batch', 'PPO rollout batch', 8),
                                  ('ppo_lr', 'PPO learning rate', '0.00001'),
                                  ('ppo_min_success', 'PPO min validation success', '.8')]:
            self.field(f, key, label, value)
        self.field(f, 'candidates', 'Candidates per target', 16)
        self.field(f, 'max_ops', 'Max operations', MAX_OPS)
        self.field(f, 'device', 'Device', 'cpu', choices=DEVICE_CHOICES)
        self.field(f, 'seed', 'Training seed', 0)
        self.field(f, 'models_dir', 'Checkpoint parent', ROOT/'Ccode/models/drive', browse='dir')
        self.actions(f, 'drive', 'Train driving', inspect='motion_dataset')

    def _selection_form(self):
        f = self.form('selection', 'Train selection', 'Selection learns energy ranking among successful bays. Raw scenes are labeled before training. Expert labels need no driving weights.')
        self.field(f, 'dataset', 'Scenes / labels', '', browse='dir')
        self.field(f, 'teacher', 'Simulation teacher', 'Trained driving model', choices=['Trained driving model', 'Expert algorithm'])
        self.field(f, 'drive_weights', 'Driving teacher weights', '', browse='file')
        self.checkbox(f, 'load_weights', 'Resume from selection weights')
        self.field(f, 'weights', 'Selection weights', '', browse='file')
        self.checkbox(f, 'transfer', 'Transfer selection parameters when changing teachers')
        for key, label, value in [('epochs', 'Epochs', 20), ('batch_size', 'Batch size', 32),
                                  ('candidates', 'Driving candidates', 16), ('max_ops', 'Driving max operations', MAX_OPS),
                                  ('seed', 'Training seed', 0)]:
            self.field(f, key, label, value)
        self.field(f, 'device', 'Device', 'cpu', choices=DEVICE_CHOICES)
        self.field(f, 'models_dir', 'Checkpoint parent', ROOT/'Ccode/models/selection', browse='dir')
        self.actions(f, 'selection', 'Train selection', inspect='dataset')

    def _demo_form(self):
        f = self.form('demo', 'Parking demo', 'Vehicles enter in sequence. They remain still during planning. Mark the target, generate all actions, and play only a validated parking trajectory. Plan the next vehicle after parking completes.')
        self.field(f, 'mode', 'Demo mode', 'Expert baseline', choices=['Expert baseline', 'Neural network'])
        self.field(f, 'drive_weights', 'Driving model', '', browse='file')
        self.field(f, 'select_weights', 'Selection model', '', browse='file')
        for key, label, value in [('count', 'Random vehicles', 5), ('seed', 'Lot seed', 0),
                                  ('candidates', 'Neural candidates', 16), ('max_ops', 'Neural max operations', MAX_OPS),
                                  ('bay_attempts', 'Neural bay attempts', 3),
                                  ('threshold', 'Reachability threshold', .5)]:
            self.field(f, key, label, value)
        self.field(f, 'device', 'Device', 'cpu', choices=DEVICE_CHOICES)
        self.field(f, 'speed', 'Playback speed', '2', choices=['1', '2', '4', '8'])
        self.actions(f, 'demo', 'Start demo', preview=True)
        self.pause_button = ttk.Button(f['frame'], text='Pause / resume', command=self.toggle_pause, state='disabled')
        self.pause_button.grid(row=f['row'], column=0, columnspan=3, sticky='w', pady=7)
        ttk.Label(f['frame'], text=f'Leave weights empty for the expert baseline (up to {MAX_OPS} operations). Neural mode needs matching models; candidate count and threshold apply only to neural mode.',
                  style='Muted.TLabel', wraplength=470).grid(row=f['row']+1, column=0, columnspan=3, sticky='w')

    def _values(self, key):
        return {name: value.get() for name, value in self.forms[key]['vars'].items()}

    def _validated(self, key):
        config = self._values(key)
        for name in ('dataset', 'dataset_root', 'motion_dataset', 'reach_dataset', 'ppo_dataset', 'models_dir',
                     'weights', 'drive_weights', 'select_weights', 'resume'):
            if name in config:
                config[name] = config[name].strip().strip('"').strip("'")
        integer_keys = ('count', 'vehicles', 'save_batch', 'workers', 'seed', 'epochs', 'reach_epochs',
                        'batch_size', 'reach_batch', 'candidates', 'max_ops', 'bay_attempts',
                        'ppo_epochs', 'ppo_episodes', 'ppo_updates', 'ppo_batch', 'ppo_validation', 'ppo_rollout_batch')
        for name in integer_keys:
            if name in config:
                try:
                    config[name] = int(config[name])
                except ValueError as exc:
                    raise ValueError('Counts, epochs, batch sizes, and seeds must be integers') from exc
                if config[name] < (0 if name == 'seed' else 1):
                    raise ValueError('Counts and epochs must be positive; seeds must be nonnegative')
        if config.get('max_ops', MAX_OPS) > MAX_OPS:
            raise ValueError(f'Maximum operations must not exceed {MAX_OPS}')
        if key == 'demo':
            config['threshold'] = float(config['threshold'])
            if not 0 <= config['threshold'] <= 1 or config['count'] > 50:
                raise ValueError('Threshold must be 0–1; the demo supports at most 50 vehicles')
            if config['bay_attempts'] > MAX_BAYS:
                raise ValueError(f'Ranked bay attempts must not exceed {MAX_BAYS}')
            config['mode'] = 'expert' if config['mode'] == 'Expert baseline' else 'driver'
            if config['mode'] == 'driver' and not all(config.get(k) for k in ('drive_weights', 'select_weights')):
                raise ValueError('Select matching driving and selection weights for neural mode')
        if key == 'drive':
            config['stage'] = {'Motion + reachability':'both', 'Motion only':'motion', 'Reachability only':'reachability', 'PPO energy only':'ppo'}[config['stage']]
            if config['stage'] == 'ppo':
                config['ppo_lr'] = float(config['ppo_lr'])
                config['ppo_min_success'] = float(config['ppo_min_success'])
                if not math.isfinite(config['ppo_lr']) or config['ppo_lr'] <= 0 or not 0 <= config['ppo_min_success'] <= 1:
                    raise ValueError('PPO learning rate must be positive and finite; minimum success rate must be 0–1')
                if not config['ppo_dataset'] or not (config['load_weights'] and config['weights']):
                    raise ValueError('PPO requires raw scenes and enabled loading of expert-pretrained driving weights')
            if config['stage'] in ('motion', 'both') and not config['motion_dataset']:
                raise ValueError('Select the motion dataset directory')
            if config['stage'] in ('reachability', 'both') and not config['reach_dataset']:
                raise ValueError('Select scenes or simulation labels for reachability training')
            if config['stage'] == 'reachability' and not (config['load_weights'] and config['weights']):
                raise ValueError('Enable driving-weight loading for reachability-only training')
        if key == 'selection':
            config['teacher'] = 'expert' if config['teacher'] == 'Expert algorithm' else 'driver'
            if not config['dataset']:
                raise ValueError('Select selection scenes or labels')
            if config['teacher'] == 'driver' and not config['drive_weights']:
                raise ValueError('Select the driving teacher weights')
        if key in ('drive', 'selection'):
            if not config['models_dir']:
                raise ValueError('Select a checkpoint output directory')
            if config['load_weights'] and not config['weights']:
                raise ValueError('Weight loading is enabled; select a checkpoint file')
            if not config['load_weights']:
                config['weights'] = None
            config['dataset_root'] = str(ROOT/'training_datasets')
        if key in ('motion', 'scenes'):
            if not config['dataset_root']:
                raise ValueError('Select an output directory for new datasets')
            config['resume'] = config['resume'].strip() or None
        return config

    def start_form(self, key):
        try:
            self.start_job(key, self._validated(key))
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror('Cannot start', str(exc), parent=self)

    def start_job(self, action, config):
        if self.controller.running:
            raise RuntimeError('Wait for the current task or stop it safely first')
        self.action, self.config_snapshot, self.final_received = action, dict(config), False
        self._dead_seen = False
        self.animation_id += 1
        self.playing = self.paused = False
        self.play_states = self.route = None
        if action in ('drive', 'selection'):
            self._show_metrics_panel(demo=False)
            self.curve_points, self.curve_phase = [], None
            self.curve_history.clear()
            self.curve_choice.set('')
            self.curve_picker.configure(values=())
            self.metric_info.set('Training curves')
            self.draw_curve()
        elif action == 'demo':
            self.demo_config = dict(config)
            self._show_metrics_panel(demo=True)
            self._reset_demo_energy()
        self.progress['value'] = 0
        self.status.set('Starting task…')
        self.controller.start(action, config)
        self._busy(True)
        self.append_log('Starting task: ' + action)

    def preview(self, key):
        values = self._values(key)
        try:
            self.start_job('preview', {'seed': int(values.get('seed', 0)), 'target': key == 'motion'})
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror('Preview failed', str(exc), parent=self)

    def inspect(self, key, field):
        path = self.forms[key]['vars'][field].get()
        if not path:
            messagebox.showinfo('Inspect dataset', 'Select a dataset directory first', parent=self)
            return
        self.start_job('inspect', {'dataset': path})

    def _busy(self, busy):
        for button in self.buttons:
            button.configure(state='disabled' if busy else 'normal')
        # Each worker receives a device snapshot; changing it cannot migrate a running task.
        for form in self.forms.values():
            control = form['controls'].get('device')
            if control is not None:
                control.configure(state='disabled' if busy else 'readonly')
        self.stop_button.configure(state='normal' if busy else 'disabled')
        self.pause_button.configure(state='normal' if busy and self.action == 'demo' else 'disabled')

    def append_log(self, text):
        self.log.configure(state='normal')
        self.log.insert('end', str(text).rstrip() + '\n')
        if int(self.log.index('end-1c').split('.')[0]) > 800:
            self.log.delete('1.0', '200.0')
        self.log.see('end')
        self.log.configure(state='disabled')

    def _poll(self):
        try:
            if self.controller.events is not None:
                for _ in range(120):
                    try:
                        event = self.controller.events.get_nowait()
                    except queue.Empty:
                        break
                    self.handle_event(event)
            if self.controller.process is not None and not self.controller.running:
                if not self.final_received:
                    # The queue feeder may finish after the process; allow another poll for the final event.
                    if getattr(self, '_dead_seen', False):
                        self.status.set('Task exited unexpectedly; check the activity log')
                        self._busy(False)
                        self.final_received = True
                    self._dead_seen = True
                else:
                    self.controller.dispose()
                    self._dead_seen = False
            if self.closing:
                if not self.controller.running:
                    self.controller.dispose(); self.destroy(); return
                if time.monotonic() - self.close_started > 15:
                    self.controller.process.terminate()
        except (tk.TclError, ValueError, OSError) as exc:
            if not self.closing:
                self.append_log(str(exc))
        self.after(60, self._poll)

    def handle_event(self, event):
        kind = event['kind']
        if kind == 'log':
            self.append_log(event['text']); return
        if 'preview' in event:
            self.preview_image = Image.fromarray(event['preview'].transpose(1, 2, 0))
            if not kind.startswith('demo'):
                self.active_vehicle = self.active_state = None
            self.draw_scene()
        if 'physical' in event:
            from avp.common import PHYS_MASS_SCALE, PHYS_LENGTH_SCALE, PHYS_WIDTH_SCALE
            physical = event['physical']
            self.show_vehicle({'mass':float(physical[0])*PHYS_MASS_SCALE,
                  'length':float(physical[1])*PHYS_LENGTH_SCALE, 'width':float(physical[2])*PHYS_WIDTH_SCALE,
                  'powertrain':'electric' if physical[8] >= .5 else 'petrol'})
        if kind in ('status', 'demo_target'):
            self.status.set(event.get('text', ''))
        if kind == 'preview':
            self.scene_caption.set('Random scene preview' + (f' · Target bay {event["target"]+1}' if event.get('target') is not None else ' · No target marked'))
            self.show_vehicle(event['vehicle'])
        if kind == 'dataset':
            self.last_output = event['path']
            self.append_log('Dataset directory: ' + event['path'])
        if kind == 'training_run':
            self.last_output = event['path']
            self.append_log('Training output directory: ' + event['path'])
        if kind == 'progress':
            self.progress['value'] = 100 * event['done'] / max(1, event['total'])
            self.status.set(f'Saved {event["done"]}/{event["total"]} · Saved batches can be resumed')
            self.scene_caption.set('Latest saved sample')
        if kind == 'batch':
            if event['phase'] == 'planning':
                self.status.set(f'Generating candidate actions · Step {event["done"]}/{event["total"]} budget · {event["elapsed_s"]:.1f}s elapsed')
            elif event['section'] == 'baseline':
                self.status.set(f'PPO initial baseline · {event["done"]}/{event["total"]} validation episodes · '
                                f'Approx. {event["remaining_s"]:.0f}s left')
            else:
                fraction = event['done'] / event['total']
                portions = {'rollout': (0., .55), 'optimization': (.55, .30), 'validation': (.85, .15), 'train': (0., .85)}
                offset, span = portions.get(event['section'], (0., 1.))
                portion = offset + span*fraction
                self.progress['value'] = 100 * (event['epoch_done'] - 1 + portion) / event['epochs']
                unit = 'episodes' if event['phase'] == 'ppo' and event['section'] in ('rollout', 'validation') else 'batches'
                self.status.set(f'{self.phase_name(event["phase"])} epoch {event["epoch"]} · {event["section"]} '
                                f'{event["done"]}/{event["total"]} {unit} · {event["rate"]:.1f} {unit}/s · '
                                f'Approx. {event["remaining_s"]:.0f}s left in this phase')
        if kind in ('split', 'dataset_info'):
            self.split_info.set(f'Train {event["train_rows"]} / validation {event["validation_rows"]} rows; grouped by lot')
            if 'train_groups' in event:
                self.split_info.set(self.split_info.get() + f'; layouts {len(event["train_groups"])}/{len(event["validation_groups"])}')
            if 'energy_train_rows' in event:
                self.split_info.set(self.split_info.get() + f'; energy-eligible {event["energy_train_rows"]}/{event["energy_validation_rows"]} rows')
            if event.get('split_path'):
                self.append_log('Validation split: ' + event['split_path'])
            if kind == 'dataset_info':
                self.scene_caption.set(f'{event["dataset_kind"]} dataset · {event["rows"]} rows · Complete and readable')
        if kind == 'loss_history':
            for metrics in event['metrics']:
                self._accept_loss_point(event['phase'], metrics)
            self.draw_curve()
            self.append_log(f'Restored {len(event["metrics"])} saved {self.phase_name(event["phase"])} metric points')
        if kind == 'epoch':
            metrics = event['metrics']
            phase = event['phase']
            self._accept_loss_point(phase, metrics)
            self.progress['value'] = 100 * event['done'] / event['total']
            self.status.set(f'{self.phase_name(event["phase"])} epoch {event["done"]}/{event["total"]} complete; saved')
            self.append_log(f'Validation: {metrics}; best checkpoint: {event.get("best_checkpoint")}')
            if event.get('best_checkpoint') and event['phase'] in ('motion', 'reachability', 'ppo'):
                path = event['best_checkpoint']
                self.forms['drive']['vars']['weights'].set(path)
                self.forms['selection']['vars']['drive_weights'].set(path)
                self.forms['demo']['vars']['drive_weights'].set(path)
                self.last_output = str(Path(path).parent)
            self.draw_curve()
        if kind == 'demo_vehicle':
            self._energy_row(event['ordinal'], None, 'Planning')
            self.playing = False
            self.route = None
            self.active_vehicle, self.active_state = event['vehicle'], event['state']
            self.show_vehicle(event['vehicle'])
            self.scene_caption.set(f'Vehicle {event["ordinal"]}/{event["total"]} · Stationary at entrance; computing')
            self.draw_scene()
        if kind == 'demo_target':
            self.scene_caption.set(f'Target bay {event["bay"]+1} · Vehicle stationary; planning')
        if kind == 'demo_plan':
            self.animation_id += 1
            animation_id = self.animation_id
            self.play_states, self.play_index = event['states'], 0
            self.route = event['states'] if event['success'] else None
            self.playing = True
            if event['success']:
                self._energy_row(event['ordinal'], event['bay'], 'Playing (planned)', event['report']['energy_kJ'])
                self.scene_caption.set(f'Bay {event["bay"]+1} · Trajectory validated; playing')
                self.status.set(f'Energy {event["report"]["energy_kJ"]:.2f} kJ · {event["report"]["n_ops"]} operations')
            else:
                self._energy_row(event['ordinal'], event['bay'], 'Not parked', 0.)
                self.scene_caption.set(event['reason'])
                self.append_log(event['reason'])
            self.after(10, lambda: self._animate(animation_id))
        if kind == 'demo_committed':
            self._record_demo_energy(event['energy_record'])
            self._update_demo_total(event['total_energy_kJ'], event['successes'])
            self.active_vehicle = self.active_state = None
            self.route = None
            self.draw_scene()
            self.progress['value'] = 100*event['done']/event['total']
            self.status.set(f'Completed {event["done"]}/{event["total"]} vehicles; {event["successes"]} parked · Total {self.demo_total_energy_kJ:.3f} kJ')
        if kind in ('completed', 'cancelled', 'error'):
            self.final_received = True
            self._busy(False)
            self.playing = False
            if self.action == 'demo':
                for row in self.energy_table.get_children():
                    values = self.energy_table.item(row, 'values')
                    if values[2] in ('Planning', 'Playing (planned)'):
                        self._energy_row(int(row), None, 'Not completed')
            if kind == 'completed':
                self.progress['value'] = 100
                self.status.set('Task complete')
                self._completed(event.get('result', {}))
            else:
                self.status.set(event['text'])
                self.append_log(event['text'])
                if kind == 'error' and not self.closing:
                    messagebox.showerror('Task incomplete', event['text'], parent=self)

    def _completed(self, result):
        if 'dataset' in result:
            path = result['dataset']
            self.last_output = path
            key = 'motion_dataset' if self.action == 'motion' else 'reach_dataset'
            self.forms['drive']['vars'][key].set(path)
            if self.action == 'scenes':
                self.forms['selection']['vars']['dataset'].set(path)
            self.append_log('Generation complete: ' + path)
        if result.get('best_ckpt'):
            path = result['best_ckpt']
            self.last_output = str(Path(path).parent)
            self.append_log('Best validation checkpoint: ' + path)
            if self.action == 'drive':
                self.forms['selection']['vars']['drive_weights'].set(path)
                self.forms['demo']['vars']['drive_weights'].set(path)
                self.forms['drive']['vars']['weights'].set(path)
            elif self.action == 'selection':
                self.forms['demo']['vars']['select_weights'].set(path)
                self.forms['selection']['vars']['weights'].set(path)
        if self.action == 'demo':
            for record in result.get('vehicle_energies', []):
                self._record_demo_energy(record)
            self._update_demo_total(result.get('total_energy_kJ', self.demo_total_energy_kJ), result['successes'])
            self.status.set(f'Demo complete · {result["successes"]}/{result["cars"]} vehicles parked · Total {self.demo_total_energy_kJ:.3f} kJ')
            self.append_log(f'Demo total parked energy: {self.demo_total_energy_kJ:.6f} kJ ({self.demo_total_energy_kJ / 3.6:.6f} Wh)')
        if self.action == 'inspect':
            self.append_log(f'Dataset inspection: {result}')
        if result.get('run_dir'):
            self.last_output = result['run_dir']
        if result.get('warning'):
            self.status.set(result['warning'])
            self.append_log(result['warning'])

    @staticmethod
    def phase_name(phase):
        return {'motion':'Driving motion', 'reachability':'Driving reachability', 'selection':'Energy ranking', 'ppo':'PPO energy'}.get(phase, phase)

    def _show_metrics_panel(self, demo=False):
        self.training_panel.grid_remove()
        self.energy_panel.grid_remove()
        (self.energy_panel if demo else self.training_panel).grid(row=0, column=0, sticky='nsew')

    def _reset_demo_energy(self):
        rows = self.energy_table.get_children()
        if rows:
            self.energy_table.delete(*rows)
        self.demo_energy_records.clear()
        self.energy_export_button.configure(state='disabled')
        self._update_demo_total(0., 0)

    def _energy_row(self, ordinal, bay, status, energy=None):
        value = f'{energy:.3f}' if energy is not None and math.isfinite(energy) else '—'
        values = (f'Car {ordinal}', bay + 1 if bay is not None else '—', status, value)
        row = str(ordinal)
        if self.energy_table.exists(row):
            self.energy_table.item(row, values=values)
        else:
            self.energy_table.insert('', 'end', iid=row, values=values)
        self.energy_table.see(row)

    def _record_demo_energy(self, record):
        ordinal = record['ordinal']
        already_recorded = ordinal in self.demo_energy_records
        self.demo_energy_records[ordinal] = dict(record)
        self.energy_export_button.configure(state='normal')
        self._energy_row(ordinal, record['bay_index'], 'Parked' if record['success'] else 'Not parked', record['energy_kJ'])
        if not already_recorded:
            self.append_log(f'Car {ordinal}: {"parked" if record["success"] else "not parked"}; energy {record["energy_kJ"]:.6f} kJ ({record["energy_Wh"]:.6f} Wh)')

    def _update_demo_total(self, energy_kJ, successes):
        self.demo_total_energy_kJ, self.demo_successes = energy_kJ, successes
        processed = len(self.demo_energy_records)
        rate = f'{successes / processed:.1%}' if processed else '—'
        mean = f'{energy_kJ / successes:.3f} kJ' if successes else '—'
        self.demo_energy_info.set(f'Total: {energy_kJ:.3f} kJ ({energy_kJ / 3.6:.6f} Wh) | '
                                  f'Parked: {successes}/{processed} | Rate: {rate} | Mean per parked car: {mean}')

    def export_energy(self):
        if not self.demo_energy_records:
            return
        path = filedialog.asksaveasfilename(parent=self, title='Export confirmed parking energy',
                                           initialfile='demo_energy.json', defaultextension='.json',
                                           filetypes=[('JSON report', '*.json'), ('CSV report', '*.csv')])
        if not path:
            return
        from avp.reports import export_demo
        from avp.environment_version import environment_id
        config = self.demo_config
        processed = len(self.demo_energy_records)
        summary = {'cars': config.get('count', processed), 'processed': processed,
                   'successes': self.demo_successes, 'total_energy_kJ': self.demo_total_energy_kJ,
                   'total_energy_Wh': self.demo_total_energy_kJ / 3.6,
                   'mean_energy_kJ': self.demo_total_energy_kJ / self.demo_successes if self.demo_successes else None,
                   'success_rate': self.demo_successes / processed if processed else None,
                   'mode': config.get('mode'), 'seed': config.get('seed'), 'environment_id': environment_id(),
                   'complete': processed == config.get('count', processed),
                   'objective': 'sequential_per_vehicle_energy_ranking',
                   'vehicle_energies': [dict(self.demo_energy_records[key]) for key in sorted(self.demo_energy_records)]}
        try:
            export_demo(summary, path)
            self.append_log('Energy report exported: ' + path)
        except (OSError, ValueError) as exc:
            messagebox.showerror('Export failed', str(exc), parent=self)

    def _accept_loss_point(self, phase, metrics):
        new_phase = phase not in self.curve_history
        point = ((metrics['epoch'], self._reported_loss(metrics, 'train_return'), self._reported_loss(metrics, 'val_return'))
                 if phase == 'ppo' else
                 (metrics['epoch'], self._reported_loss(metrics, 'train', 'loss', 'train_bce'),
                  self._reported_loss(metrics, 'val_ce', 'val_bce', 'val_loss')))
        points = self.curve_history.setdefault(phase, [])
        points[:] = sorted([old for old in points if old[0] != point[0]] + [point])
        self.curve_picker.configure(values=tuple(self.phase_name(p) for p in self.curve_history))
        if new_phase or self.curve_phase is None:
            self.curve_choice.set(self.phase_name(phase))
            self._select_curve_phase()

    def show_vehicle(self, vehicle):
        powertrain = 'Electric' if vehicle['powertrain'] == 'electric' else 'Petrol'
        self.car_info.set(f'Length {vehicle["length"]:.2f} m  ·  Width {vehicle["width"]:.2f} m  ·  '
                          f'Mass {vehicle["mass"]:.0f} kg  ·  {powertrain}')

    def draw_scene(self):
        canvas = self.scene_canvas
        canvas.delete('all')
        width, height = max(canvas.winfo_width(), 1), max(canvas.winfo_height(), 1)
        if self.preview_image is None:
            canvas.create_text(width/2, height/2, text='Parking lot overhead view', fill=MUTED, font=('Segoe UI', 15))
            return
        scale = min(width/IMG_W, height/IMG_H)
        size = max(1, round(IMG_W*scale)), max(1, round(IMG_H*scale))
        x0, y0 = (width-size[0])/2, (height-size[1])/2
        self.tk_image = ImageTk.PhotoImage(self.preview_image.resize(size, Image.Resampling.NEAREST))
        canvas.create_image(x0, y0, image=self.tk_image, anchor='nw')
        def pixel(x, y):
            return x0+(MARGIN+(x-VIEW_X_MIN)*SCALE)*scale, y0+(IMG_H-MARGIN-y*SCALE)*scale
        if self.route and self.active_vehicle:
            points = []
            offset = self.active_vehicle['length']/2-self.active_vehicle['backwheel_loc']
            for state in self.route:
                points.extend(pixel(state['x']+offset*math.cos(state['heading']), state['y']+offset*math.sin(state['heading'])))
            if len(points) >= 4:
                canvas.create_line(*points, fill='#3a91b0', width=2, dash=(4, 3))
        if self.active_vehicle and self.active_state:
            vehicle, state = self.active_vehicle, self.active_state
            c, s = math.cos(state['heading']), math.sin(state['heading'])
            def rectangle(back, front):
                values = []
                for along, across in ((back,-vehicle['width']/2), (front,-vehicle['width']/2),
                                       (front,vehicle['width']/2), (back,vehicle['width']/2)):
                    values.extend(pixel(state['x']+along*c-across*s, state['y']+along*s+across*c))
                return values
            middle = vehicle['length']/2-vehicle['backwheel_loc']
            canvas.create_polygon(*rectangle(-vehicle['backwheel_loc'], middle), fill='#dc2828', outline='')
            canvas.create_polygon(*rectangle(middle, vehicle['length']-vehicle['backwheel_loc']), fill='#820000', outline='')

    def draw_curve(self):
        canvas = self.curve
        canvas.delete('all')
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 200 or height < 130:
            canvas.create_text(8, 12, text='Enlarge the metric panel to show the chart', anchor='w', fill=MUTED)
            return
        if not self.curve_points:
            canvas.create_text(10, 25, text='Curves and best checkpoints appear after epoch validation', anchor='w', fill=MUTED)
            return
        labels = {'motion': ('Train CE + energy', 'Validation CE'),
                  'reachability': ('Train BCE', 'Validation BCE'),
                  'selection': ('Train ranking loss', 'Validation ranking loss'),
                  'ppo': ('Train return (higher better)', 'Validation return (higher better)')}
        train_label, val_label = labels.get(self.curve_phase, ('Training loss', 'Validation loss'))
        styles = ((1, ACCENT, train_label, 'train', ()),
                  (2, '#a75e2a', val_label, 'validation', (6, 4)))
        for column, color, label, tag, dash in styles:
            latest = self.curve_points[-1][column]
            value = f'{latest:.5g}' if latest is not None and math.isfinite(latest) else 'N/A'
            y = 12 + 19 * (column - 1)
            canvas.create_line(8, y, 35, y, fill=color, width=3 if column == 1 else 2,
                               dash=dash, tags=(tag + '_legend',))
            canvas.create_text(42, y, text=f'{label}: {value}', anchor='w', fill=color,
                               tags=(tag + '_legend',))
        top = 61 if self.curve_phase == 'motion' else 52
        if self.curve_phase == 'motion':
            canvas.create_text(8, 49, text='Training includes energy penalty; validation is CE only.',
                               anchor='w', fill=MUTED, font=('Segoe UI', 8))
        values = [value for point in self.curve_points for value in point[1:]
                  if value is not None and math.isfinite(value)]
        if not values:
            canvas.create_text(width / 2, (top + height) / 2, text='No finite metric values reported', fill=MUTED)
            return
        low, high = min(values), max(values)
        padding = max((high - low) * .08, abs(high) * .005, .005)
        low, high = max(0., low - padding) if low >= 0 else low - padding, high + padding
        span = high - low
        left, right, bottom = 60, width - 18, height - 38
        epochs = [point[0] for point in self.curve_points]
        first, last = min(epochs), max(epochs)
        for fraction in (0., .5, 1.):
            y = top + fraction * (bottom - top)
            canvas.create_line(left, y, right, y, fill='#e6ecef')
            canvas.create_text(left - 7, y, text=f'{high-fraction*span:.4g}', anchor='e', fill=MUTED)
        canvas.create_line(left, top, left, bottom, right, bottom, fill='#becbd2')
        ticks = sorted({first + round((last - first) * i / 4) for i in range(5)})
        def x_position(epoch):
            return left + (epoch - first) * (right - left) / (last - first) if last > first else (left + right) / 2
        for epoch in ticks:
            x = x_position(epoch)
            canvas.create_text(x, bottom + 11, text=str(epoch), fill=MUTED)
        canvas.create_text(right, height - 2, text='epoch', anchor='se', fill=MUTED)
        # Draw validation dashes over a wider solid training line so overlaps remain visible.
        for column, color, _, tag, dash in styles:
            segment = []
            def draw_segment():
                if len(segment) >= 4:
                    canvas.create_line(*segment, fill=color, width=4 if column == 1 else 2,
                                       dash=dash, tags=(tag + '_curve',))
                segment.clear()
            stride = max(1, math.ceil(len(self.curve_points) / 50))
            for index, point in enumerate(self.curve_points):
                value = point[column]
                if value is None or not math.isfinite(value):
                    draw_segment()
                    continue
                x = x_position(point[0])
                y = top + (high - value) * (bottom - top) / span
                segment.extend((x, y))
                if index % stride == 0 or index == len(self.curve_points) - 1:
                    if column == 1:
                        canvas.create_rectangle(x-2, y-2, x+2, y+2, fill=color, outline=color, tags=(tag + '_point',))
                    else:
                        canvas.create_oval(x-4, y-4, x+4, y+4, outline=color, width=2, tags=(tag + '_point',))
            draw_segment()

    @staticmethod
    def _reported_loss(metrics, *keys):
        for key in keys:
            try:
                value = float(metrics[key])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value
        return None

    def _select_curve_phase(self, event=None):
        phase = next((p for p in self.curve_history if self.phase_name(p) == self.curve_choice.get()), None)
        if phase is not None:
            self.curve_phase, self.curve_points = phase, self.curve_history[phase]
            self.metric_info.set(self.phase_name(phase) + (' returns' if phase == 'ppo' else ' loss'))
        self.draw_curve()

    def _animate(self, animation_id):
        if animation_id != self.animation_id or not self.playing or self.closing:
            return
        if self.paused:
            self.after(80, lambda: self._animate(animation_id)); return
        if self.play_index < len(self.play_states):
            self.active_state = self.play_states[self.play_index]
            self.play_index += 1
            self.draw_scene()
            speed = float(self.forms['demo']['vars']['speed'].get())
            self.after(max(15, round(DT_OP*1000/speed)), lambda: self._animate(animation_id))
        else:
            self.playing = False
            self.after(350, lambda: self._acknowledge(animation_id))

    def _acknowledge(self, animation_id):
        if animation_id != self.animation_id:
            return
        if self.controller.running and not self.controller.cancel_event.is_set():
            if self.paused:
                self.after(100, lambda: self._acknowledge(animation_id))
            else:
                self.controller.acknowledge.set()

    def toggle_pause(self):
        if self.action == 'demo' and self.controller.running:
            self.paused = not self.paused
            self.pause_button.configure(text='Resume' if self.paused else 'Pause')

    def cancel(self):
        self.controller.cancel()
        self.animation_id += 1
        self.playing = False
        self.status.set('Stopping safely; saved batches and complete epochs are retained…')
        self.stop_button.configure(state='disabled')

    def open_output(self):
        if self.last_output and Path(self.last_output).exists():
            path = Path(self.last_output)
            os.startfile(str(path if path.is_dir() else path.parent))
        else:
            messagebox.showinfo('Output directory', 'The output directory is available after a task creates files', parent=self)

    def close(self):
        self.closing, self.close_started = True, time.monotonic()
        self.playing = False
        self.controller.cancel()
        self.withdraw()
        if not self.controller.running:
            self.controller.dispose(); self.destroy()


def main():
    App().mainloop()
