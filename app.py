"""
Smart Supervise — Main Application Bootstrap & UI Orchestrator
Modular architecture: UI panels in ui/, background video streaming in core/video_engine.py
"""

import sys
import os
import gc
import time
import cv2
import threading
import customtkinter as ctk
from PIL import Image

# Optimize OpenCV for multi-core: prevent internal thread pools from thrashing CPU
cv2.setNumThreads(1)

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from core.cctv_scanner import CCTVScanner
from core.location_tracker import LocationTracker
from core.map_visualizer import MapVisualizer
from core.video_engine import VideoEngine

from ui.theme import (
    DARK_BG, PANEL_BG, ACCENT_BLUE,
    ACCENT_GREEN, ACCENT_AMBER, TEXT_DIM
)
from ui.left_panel import LeftPanel
from ui.center_grid import CenterGrid
from ui.right_panel import RightPanel


class SmartSuperviseApp(ctk.CTk):
    """
    SmartSuperviseApp: Main Application Window & Orchestrator.
    Decoupled modular architecture for zero lag and silky-smooth rendering.
    """
    def __init__(self):
        super().__init__()

        # Window Setup
        self.title("Smart Supervise — Time-Synchronized Multi-Camera CCTV Intelligence")

        # Responsive window sizing to fit laptop displays comfortably
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        target_w = min(1380, max(1000, screen_w - 60))
        target_h = min(820, max(580, screen_h - 90))
        self.geometry(f"{target_w}x{target_h}")
        self.minsize(980, 560)
        self.configure(fg_color=DARK_BG)

        # Core Engines
        self._is_closing = False
        self.scanner = CCTVScanner()
        self.tracker = LocationTracker(lost_timeout_seconds=30)
        self.map_visualizer = MapVisualizer()
        self.video_engine = VideoEngine(self.scanner, self.tracker)
        self.pulse_tick = 0

        # Whole Screen / Theater Mode State
        self.is_theater_mode = False
        self.theater_target = None
        self.bind("<Escape>", self._on_escape_key)

        # Build Modular GUI
        self._build_titlebar()
        self._build_panels()

        # Update Last Seen Banner initial state
        self.center_grid.update_last_seen_banner()

        # Start periodic GUI render loop (60ms ~ 16 FPS: keeps left panel scrolling silky smooth)
        self.after(60, self._render_loop)

        # Window close handler
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_titlebar(self):
        bar = ctk.CTkFrame(self, fg_color=PANEL_BG, height=50, corner_radius=0)
        bar.pack(fill="x", side="top")
        bar.pack_propagate(False)

        ctk.CTkLabel(
            bar, text="⬡  SMART SUPERVISE",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color=ACCENT_BLUE
        ).pack(side="left", padx=16, pady=10)

        ctk.CTkLabel(
            bar, text="Time-Synchronized Multi-Camera Search & Journey Path Engine",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_DIM
        ).pack(side="left", padx=0, pady=10)

        self.status_dot = ctk.CTkLabel(
            bar, text="●  IDLE",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=TEXT_DIM
        )
        self.status_dot.pack(side="right", padx=14)

        self.global_clock_label = ctk.CTkLabel(
            bar, text="⏱  CLOCK: 00:00:00",
            font=ctk.CTkFont(family="Courier New", size=13, weight="bold"),
            text_color=ACCENT_AMBER
        )
        self.global_clock_label.pack(side="right", padx=14)

        self.active_feeds_label = ctk.CTkLabel(
            bar, text="📹  FEEDS: Standby",
            font=ctk.CTkFont(family="Courier New", size=12, weight="bold"),
            text_color=ACCENT_BLUE
        )
        self.active_feeds_label.pack(side="right", padx=14)

    def _build_panels(self):
        main = ctk.CTkFrame(self, fg_color=DARK_BG)
        main.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        self.main_container = main

        main.grid_columnconfigure(0, weight=0, minsize=360)  # Left panel (roomy, zero-overlap width)
        main.grid_columnconfigure(1, weight=1)               # Center video grid
        main.grid_columnconfigure(2, weight=0, minsize=320)  # Right panel
        main.grid_rowconfigure(0, weight=1)

        self.left_panel = LeftPanel(main, self)
        self.left_panel.grid(row=0, column=0, padx=(0, 6), pady=0, sticky="nsew")

        self.center_grid = CenterGrid(main, self)
        self.center_grid.grid(row=0, column=1, padx=4, pady=0, sticky="nsew")

        self.right_panel = RightPanel(main, self)
        self.right_panel.grid(row=0, column=2, padx=(4, 0), pady=0, sticky="nsew")

    def _render_loop(self):
        """Throttled UI refresh loop: decouples rendering from video decoding for zero lag and no GDI leaks."""
        if getattr(self, "_is_closing", False):
            return
        tick_start = time.perf_counter()
        live_active = bool(self.video_engine.is_running and getattr(self.video_engine, "has_live_slots", False))
        try:
            self.pulse_tick += 1

            gc_div = 180 if live_active else 100
            clock_div = 9 if live_active else 5
            left_div = 5 if live_active else 3

            # Garbage collect periodically to ensure OS GDI handles never hit 10,000 threshold
            if self.pulse_tick % gc_div == 0:
                gc.collect()

            if self.video_engine.is_running:
                # Update clock in titlebar every ~300ms to eliminate string churn
                if self.pulse_tick % clock_div == 0:
                    clock_str, _ = self.video_engine.get_clock_display()
                    self.global_clock_label.configure(text=f"⏱  CLOCK: {clock_str}")

                    active_slots = [s for s in self.video_engine.slots if s["enabled"]]
                    remaining_slots = [s for s in active_slots if not s["ended"]]
                    self.active_feeds_label.configure(
                        text=f"📹  FEEDS: {len(remaining_slots)}/{len(active_slots)} Active"
                    )

                # Update Center Video Matrix (~30 FPS for live streams, ~16 FPS for file scans)
                self.center_grid.update_view(self.video_engine)

                # Update Left Panel progress badges (~165ms with zero-overhead dirty checking)
                if self.pulse_tick % left_div == 0:
                    self.left_panel.update_camera_progress(self.video_engine)

                # Update Right Panel telemetry (~300ms)
                if self.pulse_tick % clock_div == 0:
                    self.right_panel.update_view()
            else:
                # Keep map animations and right-panel radar telemetry responsive even when video is stopped/standby
                if self.center_grid.display_mode.get() == "map":
                    self.center_grid.render_full_map()
                if self.pulse_tick % 8 == 0:
                    self.right_panel.update_view()
        except Exception:
            pass
        finally:
            if not getattr(self, "_is_closing", False):
                target_ms = 33 if live_active else 60
                elapsed_ms = (time.perf_counter() - tick_start) * 1000.0
                # Always leave >= 12ms breathing room so clicks, speed controls, and scrolling stay instant
                delay_ms = max(12, int(target_ms - elapsed_ms))
                try:
                    self.after(delay_ms, self._render_loop)
                except Exception:
                    pass

    def set_status(self, text, color=TEXT_DIM):
        """Updates the status pill in the top titlebar."""
        self.status_dot.configure(text=f"●  {text}", text_color=color)

    def on_scan_finished(self):
        """Callback invoked when all recorded video feeds reach their conclusion."""
        def _update_ui():
            if getattr(self, "_is_closing", False):
                return
            self.set_status("SEARCH FINISHED — ALL FEEDS COMPLETE", ACCENT_GREEN)
            self.active_feeds_label.configure(text="📹  FEEDS: All Completed")
            self.left_panel.start_btn.configure(state="normal")
            if hasattr(self.left_panel, "pause_btn"):
                self.left_panel.pause_btn.configure(state="disabled", text="⏸  PAUSE", fg_color=DARK_BG, text_color=ACCENT_AMBER)
            self.left_panel.stop_btn.configure(state="disabled")
        try:
            self.after(0, _update_ui)
        except Exception:
            pass

    def enter_theater_mode(self, target):
        """
        Maximizes the target (cam0..cam3 or map) to capture the WHOLE screen.
        Hides left & right sidebars and gives 100% of the viewport to the selected view.
        """
        self.is_theater_mode = True
        self.theater_target = target

        # Hide sidebars
        self.left_panel.grid_remove()
        self.right_panel.grid_remove()

        # Cleanly forget old grid positioning of center_grid
        self.center_grid.grid_forget()

        # Reconfigure grid to grant 100% space to column 0, collapsing columns 1 & 2
        self.main_container.grid_columnconfigure(0, weight=1, minsize=0)
        self.main_container.grid_columnconfigure(1, weight=0, minsize=0)
        self.main_container.grid_columnconfigure(2, weight=0, minsize=0)
        self.center_grid.grid(row=0, column=0, columnspan=3, padx=2, pady=2, sticky="nsew")

        # Activate the requested view in center grid
        if target == "map":
            self.center_grid.switch_to_map()
        elif target.startswith("cam"):
            idx = int(target.replace("cam", ""))
            self.center_grid.switch_to_single_cam(idx)
        elif target == "spotlight":
            self.center_grid.switch_to_spotlight()

        self.center_grid.set_theater_active(True, target)
        if hasattr(self.center_grid, "reset_render_cache"):
            self.center_grid.reset_render_cache()
        self.set_status(f"WHOLE SCREEN VIEW: {target.upper()} (Press ESC to return)", color=ACCENT_BLUE)
        self.main_container.update_idletasks()

    def exit_theater_mode(self):
        """Restores normal 3-panel surveillance layout (Left Panel, 4-Grid, Right Panel)."""
        if not self.is_theater_mode:
            return
        self.is_theater_mode = False
        self.theater_target = None

        # Clean slate: completely forget previous grid attachments to wipe columnspan=3
        self.center_grid.grid_forget()
        self.left_panel.grid_forget()
        self.right_panel.grid_forget()

        # Restore column widths and constraints
        self.main_container.grid_columnconfigure(0, weight=0, minsize=360)
        self.main_container.grid_columnconfigure(1, weight=1, minsize=0)
        self.main_container.grid_columnconfigure(2, weight=0, minsize=320)
        self.main_container.grid_rowconfigure(0, weight=1)

        # Re-grid all 3 panels cleanly with explicit column and columnspan=1
        self.left_panel.grid(row=0, column=0, columnspan=1, padx=(0, 6), pady=0, sticky="nsew")
        self.center_grid.grid(row=0, column=1, columnspan=1, padx=4, pady=0, sticky="nsew")
        self.right_panel.grid(row=0, column=2, columnspan=1, padx=(4, 0), pady=0, sticky="nsew")

        self.center_grid.set_theater_active(False)
        self.center_grid.switch_to_grid()
        if hasattr(self.center_grid, "reset_render_cache"):
            self.center_grid.reset_render_cache()
        self.set_status("Returned to 4-Grid Surveillance Matrix", color=ACCENT_GREEN)

        self.main_container.update_idletasks()
        try:
            self.right_panel.update_view()
        except Exception:
            pass

    def toggle_theater_mode(self, target=None):
        """Toggles between Whole Screen and standard 3-panel matrix view."""
        if self.is_theater_mode:
            self.exit_theater_mode()
        else:
            if target is None:
                current_mode = self.center_grid.display_mode.get()
                target = current_mode if current_mode != "grid" else "cam0"
            self.enter_theater_mode(target)

    def _on_escape_key(self, event=None):
        """Hotkey: Escape exits Whole Screen view back to normal 4-Grid."""
        if self.is_theater_mode:
            self.exit_theater_mode()

    def _on_close(self):
        """Safely stops video engine and shuts down window without access violations."""
        self._is_closing = True
        try:
            self.video_engine.stop()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass


# ─── Application Entry Point ─────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        app = SmartSuperviseApp()
        app.mainloop()
    except KeyboardInterrupt:
        print("\n[INFO] Smart Supervise closed cleanly (Ctrl+C).")
        sys.exit(0)
