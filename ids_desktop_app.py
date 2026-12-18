"""
ids_desktop_app.py
====================
Application desktop complète (Tkinter) pour le système IDS.

Fonctionnalités :
  - Onglet "Monitoring" : lance/arrête une simulation de flux en temps réel,
    tableau live des décisions (normal / attaquant + type), graphique
    d'erreur de reconstruction mis à jour en direct, compteurs (total,
    alertes, faux positifs si vérité connue).
  - Onglet "Scénario" : rejoue le scénario d'attaque complet (DoS, probe,
    brute force, r2u) capturé précédemment.
  - Onglet "Modèle" : ré-entraîne les modèles (autoencoder + classifier)
    depuis l'interface, affiche le statut.
  - Barre de statut : seuil d'anomalie courant, nombre de flux traités.

Prérequis (à installer en local si absent) :
    pip install scikit-learn pandas numpy joblib matplotlib
    # tkinter fait partie de la bibliothèque standard Python ;
    # sur certaines distributions Linux : sudo apt install python3-tk

Lancement :
    python3 ids_desktop_app.py
"""

import json
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import joblib
import numpy as np

from data_generator import generate_dataset, FEATURES, _normal_flow, _dos_flow, _probe_flow, _brute_force_flow, _r2u_flow
from models import reconstruction_error

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

ARTIFACT_FILES = [
    "artifacts_autoencoder.pkl", "artifacts_classifier.pkl",
    "artifacts_scaler.pkl", "artifacts_label_encoder.pkl", "artifacts_threshold.json",
]

MAX_POINTS_ON_CHART = 60

# ---------------------------------------------------------------------------
# Thème noir pur (ttk "clam" est le seul theme ttk facilement re-stylable)
# ---------------------------------------------------------------------------
BG = "#000000"
PANEL = "#0a0a0a"
BORDER = "#1e1e1e"
TEXT = "#e8e8e8"
MUTED = "#6a6a6a"
TEAL = "#4fd1c5"
ALERT = "#ff6b57"
ALERT_ROW_BG = "#2a0f0c"


def apply_dark_theme(root):
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL,
                     bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER,
                     font=("Segoe UI", 10))
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=TEXT)
    style.configure("TButton", background=PANEL, foreground=TEXT, bordercolor=BORDER,
                     padding=6, focuscolor=TEAL)
    style.map("TButton", background=[("active", "#161616"), ("disabled", "#0a0a0a")],
               foreground=[("disabled", MUTED)])

    style.configure("TNotebook", background=BG, bordercolor=BORDER, tabmargins=[2, 4, 2, 0])
    style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=[14, 7],
                     bordercolor=BORDER)
    style.map("TNotebook.Tab", background=[("selected", BG)],
               foreground=[("selected", TEAL)])

    style.configure("Treeview", background=PANEL, foreground=TEXT, fieldbackground=PANEL,
                     bordercolor=BORDER, rowheight=24)
    style.configure("Treeview.Heading", background="#111111", foreground=MUTED,
                     bordercolor=BORDER, relief="flat")
    style.map("Treeview", background=[("selected", "#1a1a1a")], foreground=[("selected", TEAL)])


class IDSApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("IDS - Détection d'intrusion temps réel")
        self.geometry("1000x650")
        self.minsize(860, 560)
        apply_dark_theme(self)

        self.event_queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.worker_thread = None

        self.errors_history = []
        self.stats = {"total": 0, "alerts": 0}

        self.ae = self.clf = self.scaler = self.label_encoder = None
        self.threshold = None

        self._build_ui()
        self._try_load_models()
        self.after(150, self._poll_queue)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)

        self.tab_monitor = ttk.Frame(notebook)
        self.tab_scenario = ttk.Frame(notebook)
        self.tab_model = ttk.Frame(notebook)
        notebook.add(self.tab_monitor, text="Monitoring temps réel")
        notebook.add(self.tab_scenario, text="Scénario d'attaque")
        notebook.add(self.tab_model, text="Modèle")

        self._build_monitor_tab()
        self._build_scenario_tab()
        self._build_model_tab()

        self.status_var = tk.StringVar(value="Modèles non chargés.")
        status_bar = ttk.Label(self, textvariable=self.status_var, anchor="w",
                                relief="sunken", padding=(6, 3))
        status_bar.pack(fill="x", side="bottom")

    def _build_monitor_tab(self):
        top = ttk.Frame(self.tab_monitor)
        top.pack(fill="x", pady=6)

        self.btn_start = ttk.Button(top, text="Démarrer", command=self._start_monitoring)
        self.btn_start.pack(side="left", padx=4)
        self.btn_stop = ttk.Button(top, text="Arrêter", command=self._stop_monitoring, state="disabled")
        self.btn_stop.pack(side="left", padx=4)

        self.lbl_total = ttk.Label(top, text="Flux: 0")
        self.lbl_total.pack(side="left", padx=16)
        self.lbl_alerts = ttk.Label(top, text="Alertes: 0", foreground=ALERT)
        self.lbl_alerts.pack(side="left", padx=16)

        body = ttk.Frame(self.tab_monitor)
        body.pack(fill="both", expand=True)

        # Table (left)
        columns = ("num", "verdict", "type", "err", "lat", "verite")
        self.tree = ttk.Treeview(body, columns=columns, show="headings", height=18)
        headers = {"num": "#", "verdict": "Verdict", "type": "Type", "err": "Erreur",
                   "lat": "Latence(ms)", "verite": "Vérité"}
        widths = {"num": 40, "verdict": 130, "type": 100, "err": 70, "lat": 90, "verite": 90}
        for c in columns:
            self.tree.heading(c, text=headers[c])
            self.tree.column(c, width=widths[c], anchor="center")
        self.tree.pack(side="left", fill="both", expand=True, padx=(0, 6))

        self.tree.tag_configure("alert", background=ALERT_ROW_BG, foreground=ALERT)
        self.tree.tag_configure("normal", background=PANEL, foreground=TEXT)

        # Chart (right)
        chart_frame = ttk.Frame(body)
        chart_frame.pack(side="right", fill="both", expand=True)

        self.fig = Figure(figsize=(5, 4), dpi=100, facecolor=BG)
        self.ax = self.fig.add_subplot(111)
        self._style_axes()
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().configure(bg=BG, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _style_axes(self):
        self.ax.set_facecolor(BG)
        self.ax.set_title("Erreur de reconstruction (live)", color=TEXT, fontsize=10)
        self.ax.set_xlabel("flux #", color=MUTED, fontsize=9)
        self.ax.set_ylabel("erreur", color=MUTED, fontsize=9)
        self.ax.tick_params(colors=MUTED, labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_color(BORDER)
        self.ax.grid(True, color=BORDER, linewidth=0.6, alpha=0.6)

    def _build_scenario_tab(self):
        top = ttk.Frame(self.tab_scenario)
        top.pack(fill="x", pady=6)
        ttk.Label(top, text="Rejoue un scénario réaliste : trafic normal + rafales "
                             "(DoS, probe, brute force, r2u).").pack(side="left", padx=4)
        ttk.Button(top, text="Lancer le scénario", command=self._run_scenario).pack(side="left", padx=8)

        self.scenario_text = tk.Text(self.tab_scenario, height=28, font=("Courier New", 10),
                                      bg=PANEL, fg=TEXT, insertbackground=TEXT,
                                      relief="flat", highlightthickness=1,
                                      highlightbackground=BORDER, highlightcolor=BORDER)
        self.scenario_text.pack(fill="both", expand=True, padx=4, pady=4)
        self.scenario_text.tag_configure("alert", foreground=ALERT)
        self.scenario_text.tag_configure("ok", foreground=TEAL)

    def _build_model_tab(self):
        frame = ttk.Frame(self.tab_model)
        frame.pack(fill="both", expand=True, padx=12, pady=12)

        ttk.Label(frame, text="Statut des artefacts modèle :", font=("", 11, "bold")).pack(anchor="w")
        self.model_status_var = tk.StringVar(value="")
        ttk.Label(frame, textvariable=self.model_status_var, justify="left").pack(anchor="w", pady=6)

        ttk.Button(frame, text="(Ré)entraîner les modèles", command=self._retrain_models).pack(anchor="w", pady=10)
        self.train_log = tk.Text(frame, height=20, font=("Courier New", 10),
                                  bg=PANEL, fg=TEXT, insertbackground=TEXT,
                                  relief="flat", highlightthickness=1,
                                  highlightbackground=BORDER, highlightcolor=BORDER)
        self.train_log.pack(fill="both", expand=True)

    # ------------------------------------------------------------------
    # Model loading / training
    # ------------------------------------------------------------------
    def _try_load_models(self):
        if all(os.path.exists(f) for f in ARTIFACT_FILES):
            self._load_models()
        else:
            self.status_var.set("Modèles absents. Va dans l'onglet 'Modèle' pour entraîner.")
            self.model_status_var.set("Aucun modèle entraîné trouvé sur le disque.")

    def _load_models(self):
        self.ae = joblib.load("artifacts_autoencoder.pkl")
        self.clf = joblib.load("artifacts_classifier.pkl")
        self.scaler = joblib.load("artifacts_scaler.pkl")
        self.label_encoder = joblib.load("artifacts_label_encoder.pkl")
        with open("artifacts_threshold.json") as f:
            self.threshold = json.load(f)["threshold"]
        self.status_var.set(f"Modèles chargés. Seuil d'anomalie = {self.threshold:.4f}")
        self.model_status_var.set(
            f"Modèles chargés depuis le disque.\nSeuil d'anomalie: {self.threshold:.4f}\n"
            f"Classes connues: {list(self.label_encoder.classes_)}"
        )

    def _retrain_models(self):
        self.train_log.delete("1.0", tk.END)
        self.train_log.insert(tk.END, "Entraînement en cours...\n")
        self.update_idletasks()
        threading.Thread(target=self._train_worker, daemon=True).start()

    def _train_worker(self):
        # Import local pour ne pas alourdir le démarrage de l'app
        import train as train_module
        import io
        import contextlib

        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                train_module.main()
        except Exception as e:
            self.event_queue.put(("train_error", str(e)))
            return
        self.event_queue.put(("train_done", buf.getvalue()))

    # ------------------------------------------------------------------
    # Real-time monitoring (background thread)
    # ------------------------------------------------------------------
    def _start_monitoring(self):
        if self.ae is None:
            messagebox.showwarning("Modèle manquant", "Entraîne d'abord les modèles (onglet 'Modèle').")
            return
        self.stop_flag.clear()
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.worker_thread = threading.Thread(target=self._monitor_worker, daemon=True)
        self.worker_thread.start()

    def _stop_monitoring(self):
        self.stop_flag.set()
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")

    def _monitor_worker(self):
        """Tourne dans un thread séparé. En prod, remplace generate_dataset()
        par une vraie source (Zeek/Suricata JSON, Kafka consumer, capture live)."""
        idx = 0
        while not self.stop_flag.is_set():
            df = generate_dataset(n_normal=6, n_attack_each=1)
            df = df.sample(frac=1.0).reset_index(drop=True)
            for _, row in df.iterrows():
                if self.stop_flag.is_set():
                    return
                res = self._classify(row)
                res["num"] = idx
                idx += 1
                self.event_queue.put(("flow", res))
                time.sleep(0.25)

    def _classify(self, row):
        x = row[FEATURES].values.reshape(1, -1).astype(float)
        x_scaled = self.scaler.transform(x)
        err = float(reconstruction_error(self.ae, x_scaled)[0])
        is_suspect = err > self.threshold

        verdict, attack_type = "normal", None
        if is_suspect:
            proba = self.clf.predict_proba(x_scaled)[0]
            i = int(np.argmax(proba))
            pred_label = self.label_encoder.inverse_transform([i])[0]
            verdict = "attaquant" if pred_label != "normal" else "suspect"
            attack_type = pred_label

        return {
            "verdict": verdict, "attack_type": attack_type,
            "error": round(err, 4), "latency_ms": 0.0,
            "true_label": row["label"],
        }

    # ------------------------------------------------------------------
    # Scenario replay (blocking-ish but chunked with after())
    # ------------------------------------------------------------------
    def _run_scenario(self):
        if self.ae is None:
            messagebox.showwarning("Modèle manquant", "Entraîne d'abord les modèles (onglet 'Modèle').")
            return
        self.scenario_text.delete("1.0", tk.END)
        segments = [
            ("normal", _normal_flow(12)), ("dos", _dos_flow(6)),
            ("normal", _normal_flow(5)), ("probe", _probe_flow(5)),
            ("normal", _normal_flow(4)), ("brute_force", _brute_force_flow(6)),
            ("normal", _normal_flow(6)), ("r2u", _r2u_flow(4)),
            ("normal", _normal_flow(8)),
        ]
        rows = []
        for label, df in segments:
            df = df.copy()
            df["label"] = label
            rows.extend(df.to_dict("records"))
        self._scenario_rows = rows
        self._scenario_i = 0
        self._scenario_step()

    def _scenario_step(self):
        if self._scenario_i >= len(self._scenario_rows):
            self.scenario_text.insert(tk.END, "\n=== Scénario terminé ===\n")
            return
        import pandas as pd
        row = pd.Series(self._scenario_rows[self._scenario_i])
        res = self._classify(row)
        tag = "alert" if res["verdict"] == "attaquant" else "ok"
        line = (f"t={self._scenario_i:03d}  {res['verdict']:<12} "
                f"err={res['error']:<8} type={res['attack_type']}  (vérité: {res['true_label']})\n")
        self.scenario_text.insert(tk.END, line, tag)
        self.scenario_text.see(tk.END)
        self._scenario_i += 1
        self.after(60, self._scenario_step)

    # ------------------------------------------------------------------
    # Queue polling -> UI updates (must run on main thread)
    # ------------------------------------------------------------------
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.event_queue.get_nowait()
                if kind == "flow":
                    self._on_flow(payload)
                elif kind == "train_done":
                    self.train_log.insert(tk.END, payload)
                    self.train_log.insert(tk.END, "\n=== Terminé, rechargement des modèles ===\n")
                    self._load_models()
                elif kind == "train_error":
                    self.train_log.insert(tk.END, f"\nERREUR: {payload}\n")
        except queue.Empty:
            pass
        self.after(150, self._poll_queue)

    def _on_flow(self, res):
        self.stats["total"] += 1
        is_alert = res["verdict"] == "attaquant"
        if is_alert:
            self.stats["alerts"] += 1

        tag = "alert" if is_alert else "normal"
        self.tree.insert("", 0, values=(
            res["num"], res["verdict"], res["attack_type"] or "-",
            res["error"], res["latency_ms"], res["true_label"]
        ), tags=(tag,))
        children = self.tree.get_children()
        if len(children) > 200:
            self.tree.delete(children[-1])

        self.lbl_total.config(text=f"Flux: {self.stats['total']}")
        self.lbl_alerts.config(text=f"Alertes: {self.stats['alerts']}")

        self.errors_history.append(res["error"])
        if len(self.errors_history) > MAX_POINTS_ON_CHART:
            self.errors_history.pop(0)
        self._redraw_chart()

    def _redraw_chart(self):
        self.ax.clear()
        self._style_axes()
        xs = list(range(len(self.errors_history)))
        self.ax.plot(xs, self.errors_history, color=TEAL, linewidth=1.5)
        if self.threshold:
            self.ax.axhline(self.threshold, color=MUTED, linestyle="--", linewidth=1)
        colors = [ALERT if e > (self.threshold or 1e9) else TEAL for e in self.errors_history]
        self.ax.scatter(xs, self.errors_history, c=colors, s=14, zorder=3)
        self.canvas.draw_idle()


if __name__ == "__main__":
    app = IDSApp()
    app.mainloop()
