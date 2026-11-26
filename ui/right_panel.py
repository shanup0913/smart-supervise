"""
RightPanel: Modern Cyber-Surveillance telemetry sidebar.
Features:
- Dual-Mode Tab Switcher: "📋 Sighting Feed" (Visual Cards + Snapshots) & "🗺️ Route Radar" (Interactive Canvas)
- Visual Movement Journey Path indicator & quick-access actions
- True Graphical Flowchart Modal: interactive station cards with badges, timestamps, confidence, and vector connectors
- Chronological Sighting Cards with snapshot thumbnails, transit pills, and dwell duration
- Direct CSV & JSON forensic report exports
"""

import os
import math
import tkinter as tk
import customtkinter as ctk
from tkinter import messagebox
from PIL import Image

from ui.theme import (
    DARK_BG, PANEL_BG, CARD_BG, CARD_HOVER,
    ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN,
    ACCENT_RED, ACCENT_AMBER, ACCENT_PURPLE,
    TEXT_LIGHT, TEXT_DIM, TEXT_MUTED,
    BORDER_DARK, BORDER_LIGHT
)


class RightPanel(ctk.CTkFrame):
    """Right telemetry sidebar: visual sighting feed, radar mini-map, journey route, and graphical flowchart."""
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=PANEL_BG, corner_radius=12)
        self.app = app

        # Reactive / Dirty-checking state
        self._last_timeline_hash = None
        self._last_route_text = ""
        self._snap_cache = {}
        self._feed_cards = []

        self.active_tab = ctk.StringVar(value="📋 Sighting Feed")

        self._build_ui()

    def _build_ui(self):
        # ── 1. Action Buttons & Stats Pinned to BOTTOM ──
        bottom_box = ctk.CTkFrame(self, fg_color="transparent")
        bottom_box.pack(side="bottom", fill="x", padx=8, pady=(0, 8))

        ctk.CTkButton(
            bottom_box, text="Clear Timeline",
            command=self._clear_timeline,
            fg_color=CARD_BG, hover_color=DARK_BG,
            border_width=1, border_color=ACCENT_RED,
            corner_radius=8, height=28,
            font=ctk.CTkFont(size=11)
        ).pack(side="bottom", fill="x", pady=(2, 0))

        ctk.CTkButton(
            bottom_box, text="Export Movement Report (CSV+JSON)",
            command=self._export_timeline,
            fg_color=CARD_BG, hover_color=DARK_BG,
            border_width=1, border_color=ACCENT_AMBER,
            corner_radius=8, height=30,
            font=ctk.CTkFont(size=11, weight="bold")
        ).pack(side="bottom", fill="x", pady=(4, 0))

        # Stats strip
        stats = ctk.CTkFrame(bottom_box, fg_color=CARD_BG, corner_radius=8)
        stats.pack(side="bottom", fill="x", pady=(4, 0))

        self.sightings_label = ctk.CTkLabel(
            stats, text="Total Sightings: 0",
            font=ctk.CTkFont(size=11), text_color=TEXT_DIM
        )
        self.sightings_label.pack(pady=(4, 1), padx=8, anchor="w")

        self.time_since_label = ctk.CTkLabel(
            stats, text="Last seen: —",
            font=ctk.CTkFont(size=11), text_color=TEXT_DIM
        )
        self.time_since_label.pack(pady=(0, 4), padx=8, anchor="w")

        # ── 2. Top Header & Tab Switcher ──
        top_box = ctk.CTkFrame(self, fg_color="transparent")
        top_box.pack(side="top", fill="x", padx=8, pady=(8, 4))

        self.tab_selector = ctk.CTkSegmentedButton(
            top_box,
            values=["📋 Sighting Feed", "🗺️ Route Radar"],
            variable=self.active_tab,
            command=self._on_tab_change,
            selected_color=ACCENT_BLUE,
            height=26,
            font=ctk.CTkFont(size=11, weight="bold")
        )
        self.tab_selector.pack(fill="x", pady=(0, 6))

        # Journey Route Summary Card
        journey_card = ctk.CTkFrame(top_box, fg_color=CARD_BG, corner_radius=8)
        journey_card.pack(fill="x", pady=(0, 2))

        ctk.CTkLabel(
            journey_card, text="📍 TARGET MOVEMENT ROUTE:",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=ACCENT_AMBER
        ).pack(pady=(4, 1), padx=8, anchor="w")

        self.journey_route_label = ctk.CTkLabel(
            journey_card, text="Waiting for sightings...",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=TEXT_LIGHT,
            wraplength=290, justify="left"
        )
        self.journey_route_label.pack(padx=8, pady=(0, 4), anchor="w")

        btn_row = ctk.CTkFrame(journey_card, fg_color="transparent")
        btn_row.pack(fill="x", padx=6, pady=(0, 6))

        ctk.CTkButton(
            btn_row, text="📊 Visual Flowchart",
            command=self._show_journey_modal,
            fg_color=DARK_BG, hover_color=PANEL_BG,
            border_width=1, border_color=ACCENT_AMBER,
            corner_radius=6, height=24,
            font=ctk.CTkFont(size=10, weight="bold")
        ).pack(side="left", fill="x", expand=True, padx=(0, 2))

        ctk.CTkButton(
            btn_row, text="🗺️ Open Full Map",
            command=lambda: self.app.enter_theater_mode("map"),
            fg_color=DARK_BG, hover_color=PANEL_BG,
            border_width=1, border_color=ACCENT_BLUE,
            corner_radius=6, height=24,
            font=ctk.CTkFont(size=10, weight="bold")
        ).pack(side="left", fill="x", expand=True, padx=(2, 0))

        # ── 3. Middle Dynamic Viewports (Feed vs Radar) ──
        # View A: Visual Sighting Cards Feed
        self.feed_scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.feed_scroll.pack(side="top", fill="both", expand=True, padx=4, pady=(2, 6))

        self.empty_feed_label = ctk.CTkLabel(
            self.feed_scroll,
            text="No target sightings recorded yet.\nStart scanning or upload target to track.",
            font=ctk.CTkFont(size=11), text_color=TEXT_MUTED,
            justify="center"
        )
        self.empty_feed_label.pack(pady=30, padx=12)

        # View B: Radar Mini-Map Frame
        self.radar_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.mini_map_canvas = tk.Canvas(
            self.radar_frame, height=210, bg="#0b0d18",
            highlightthickness=0, cursor="hand2"
        )
        self.mini_map_canvas.pack(fill="both", expand=True, padx=4, pady=(4, 4))
        self.mini_map_canvas.bind("<Button-1>", lambda e: self.app.enter_theater_mode("map"))

        # Map Blueprint Controls Strip (Upload, Demo Floorplan, Clear)
        map_tools = ctk.CTkFrame(self.radar_frame, fg_color=CARD_BG, corner_radius=6)
        map_tools.pack(fill="x", padx=4, pady=(0, 4))

        ctk.CTkButton(
            map_tools, text="🖼️ Upload Map",
            command=self._on_upload_blueprint,
            fg_color=DARK_BG, hover_color=PANEL_BG,
            border_width=1, border_color=ACCENT_BLUE,
            text_color=ACCENT_BLUE,
            corner_radius=6, height=24,
            font=ctk.CTkFont(size=9, weight="bold")
        ).pack(side="left", fill="x", expand=True, padx=2, pady=2)

        ctk.CTkButton(
            map_tools, text="📐 Demo Map",
            command=self._on_load_demo_blueprint,
            fg_color=DARK_BG, hover_color=PANEL_BG,
            border_width=1, border_color=ACCENT_GREEN,
            text_color=ACCENT_GREEN,
            corner_radius=6, height=24,
            font=ctk.CTkFont(size=9, weight="bold")
        ).pack(side="left", fill="x", expand=True, padx=2, pady=2)

        ctk.CTkButton(
            map_tools, text="🗑️ Clear",
            command=self._on_clear_blueprint,
            fg_color=DARK_BG, hover_color=PANEL_BG,
            border_width=1, border_color="#662222",
            text_color="#f87171",
            corner_radius=6, height=24,
            font=ctk.CTkFont(size=9, weight="bold")
        ).pack(side="left", fill="x", expand=True, padx=2, pady=2)

        ctk.CTkButton(
            self.radar_frame, text="🗺️ Enlarge Full Map (Theater Mode)",
            command=lambda: self.app.enter_theater_mode("map"),
            fg_color=DARK_BG, hover_color=CARD_BG,
            border_width=1, border_color=ACCENT_BLUE,
            corner_radius=6, height=26,
            font=ctk.CTkFont(size=10, weight="bold")
        ).pack(fill="x", padx=4, pady=(0, 4))

    def _on_tab_change(self, value):
        if "Radar" in value:
            self.feed_scroll.pack_forget()
            self.radar_frame.pack(side="top", fill="both", expand=True, padx=4, pady=(2, 6))
        else:
            self.radar_frame.pack_forget()
            self.feed_scroll.pack(side="top", fill="both", expand=True, padx=4, pady=(2, 6))

    def update_view(self):
        """Dirty-checked view update to render sighting cards and radar map without lag."""
        current_tab = self.active_tab.get()

        # 1. Update Mini Radar Map if tab is visible
        if "Radar" in current_tab:
            mw = self.mini_map_canvas.winfo_width() or 290
            mh = self.mini_map_canvas.winfo_height() or 220
            route = self.app.tracker.get_journey_route()
            cam_names = [s["location"] for s in self.app.video_engine.slots]
            self.app.map_visualizer.draw_map(
                self.mini_map_canvas, mw, mh,
                route=route, camera_names=cam_names,
                last_known=self.app.tracker.last_known,
                pulse_tick=self.app.pulse_tick, is_mini=True
            )

        # 2. Update Stats
        summary = self.app.tracker.get_timeline_summary()
        self.sightings_label.configure(text=f"Total Sightings: {summary['total_sightings']}")
        if summary["time_since_last_seen"]:
            self.time_since_label.configure(text=f"Last seen: {summary['time_since_last_seen']} ago")
        else:
            self.time_since_label.configure(text="Last seen: —")

        # 3. Update Route Arrow Text
        route_arrow = self.app.tracker.get_journey_arrow_str()
        if route_arrow != self._last_route_text:
            self.journey_route_label.configure(text=route_arrow)
            self._last_route_text = route_arrow

        # 4. Dirty-Check & Render Visual Sighting Cards
        timeline = self.app.tracker.timeline
        t_len = len(timeline)
        last_epoch = timeline[-1]["time_epoch"] if t_len > 0 else 0
        cur_hash = (t_len, last_epoch)

        if cur_hash != self._last_timeline_hash:
            self._last_timeline_hash = cur_hash
            self._render_sighting_cards(timeline)

    def _render_sighting_cards(self, timeline):
        """Builds clean, visual timeline cards for sightings without UI flicker."""
        if not timeline:
            if not self.empty_feed_label.winfo_manager():
                self.empty_feed_label.pack(pady=30, padx=12)
            for widget in self._feed_cards:
                widget.destroy()
            self._feed_cards.clear()
            return

        if self.empty_feed_label.winfo_manager():
            self.empty_feed_label.pack_forget()

        # Existing cards count vs needed
        for widget in self._feed_cards:
            widget.destroy()
        self._feed_cards.clear()

        # Render recent entries in reverse chronological order (latest on top)
        for i, entry in enumerate(reversed(timeline)):
            card = ctk.CTkFrame(self.feed_scroll, fg_color=CARD_BG, corner_radius=8, border_width=1, border_color=BORDER_DARK)
            card.pack(fill="x", padx=2, pady=3)
            self._feed_cards.append(card)

            # Top Row: Index Badge, Video Time & Clock Time
            top_row = ctk.CTkFrame(card, fg_color="transparent")
            top_row.pack(fill="x", padx=8, pady=(5, 2))

            idx = entry.get("index", len(timeline) - i)
            ctk.CTkLabel(
                top_row, text=f"#{idx}",
                font=ctk.CTkFont(size=10, weight="bold"),
                text_color=ACCENT_CYAN
            ).pack(side="left")

            vt = entry.get("video_time", "")
            ts = entry.get("timestamp", "").split(" ")[-1] if " " in entry.get("timestamp", "") else entry.get("timestamp", "")
            time_txt = f"⏱ {vt}" if vt else f"🕒 {ts}"
            ctk.CTkLabel(
                top_row, text=time_txt,
                font=ctk.CTkFont(size=9, weight="bold"),
                text_color=TEXT_DIM
            ).pack(side="left", padx=(6, 0))

            # Status Tag (ORIGIN / TRANSIT / RETURN / LAST SEEN)
            is_latest = (i == 0)
            etype = entry.get("type", "TRANSIT")
            if is_latest:
                tag_txt = "LAST SEEN"
                tag_col = ACCENT_RED
            elif etype == "RETURN":
                tag_txt = "RETURN"
                tag_col = ACCENT_AMBER
            elif idx == 1:
                tag_txt = "ORIGIN"
                tag_col = ACCENT_GREEN
            else:
                tag_txt = "TRANSIT"
                tag_col = ACCENT_BLUE

            tag_lbl = ctk.CTkLabel(
                top_row, text=tag_txt,
                font=ctk.CTkFont(size=8, weight="bold"),
                text_color=tag_col
            )
            tag_lbl.pack(side="right")

            # Middle Row: Optional Snapshot Thumbnail + Camera Info
            mid_row = ctk.CTkFrame(card, fg_color="transparent")
            mid_row.pack(fill="x", padx=8, pady=(1, 5))

            snap_path = entry.get("snapshot_path") or ""
            thumb_cimg = None
            if snap_path and os.path.isfile(snap_path):
                if snap_path in self._snap_cache:
                    thumb_cimg = self._snap_cache[snap_path]
                else:
                    try:
                        pil_img = Image.open(snap_path)
                        thumb_cimg = ctk.CTkImage(pil_img, size=(48, 48))
                        self._snap_cache[snap_path] = thumb_cimg
                    except Exception:
                        thumb_cimg = None

            if thumb_cimg is not None:
                img_lbl = ctk.CTkLabel(mid_row, image=thumb_cimg, text="")
                img_lbl.image = thumb_cimg
                img_lbl.pack(side="left", padx=(0, 8))

            info_box = ctk.CTkFrame(mid_row, fg_color="transparent")
            info_box.pack(side="left", fill="both", expand=True)

            cam_name = entry.get("camera", "Camera")
            ctk.CTkLabel(
                info_box, text=cam_name,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=TEXT_LIGHT, anchor="w"
            ).pack(fill="x")

            sub_txt = f"Confidence: {int(entry.get('confidence', 0.8) * 100)}%"
            dwell = entry.get("dwell_str", "")
            if dwell and dwell not in ["Arrived", "Present"]:
                sub_txt += f"  ·  Dwell: {dwell}"

            ctk.CTkLabel(
                info_box, text=sub_txt,
                font=ctk.CTkFont(size=9),
                text_color=TEXT_DIM, anchor="w"
            ).pack(fill="x", pady=(1, 0))

    def _show_journey_modal(self):
        """Displays a clean graphical node flowchart modal showing the step-by-step journey."""
        route = self.app.tracker.get_journey_route()
        modal = ctk.CTkToplevel(self)
        modal.title("Complete Movement Journey Flowchart")
        modal.geometry("680x620")
        modal.configure(fg_color=DARK_BG)
        modal.grab_set()

        # Header Banner
        hdr_frame = ctk.CTkFrame(modal, fg_color=CARD_BG, corner_radius=10)
        hdr_frame.pack(fill="x", padx=14, pady=(14, 8))

        ctk.CTkLabel(
            hdr_frame, text="🗺️ COMPLETE MOVEMENT JOURNEY FLOWCHART",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=ACCENT_GREEN
        ).pack(pady=(8, 2), padx=12, anchor="w")

        route_summary = self.app.tracker.get_journey_arrow_str()
        ctk.CTkLabel(
            hdr_frame, text=f"Route: {route_summary}",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=TEXT_DIM
        ).pack(pady=(0, 8), padx=12, anchor="w")

        # Scrollable Flowchart Body
        flow_scroll = ctk.CTkScrollableFrame(modal, fg_color=PANEL_BG, corner_radius=10)
        flow_scroll.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        if not route:
            ctk.CTkLabel(
                flow_scroll, text="No target sightings recorded yet.\nStart camera scanning to generate movement flowchart.",
                font=ctk.CTkFont(size=12), text_color=TEXT_MUTED
            ).pack(pady=80)
        else:
            total_steps = len(route)
            for i, step in enumerate(route):
                is_first = (i == 0)
                is_last = (i == total_steps - 1)
                is_ret = step.get("is_return", False)

                if is_first:
                    tag_name = "START / ORIGIN"
                    tag_col = ACCENT_GREEN
                elif is_last:
                    tag_name = "DESTINATION / LAST SEEN"
                    tag_col = ACCENT_RED
                elif is_ret:
                    tag_name = "RETURN STATION"
                    tag_col = ACCENT_AMBER
                else:
                    tag_name = "TRANSIT STATION"
                    tag_col = ACCENT_BLUE

                step_card = ctk.CTkFrame(flow_scroll, fg_color=CARD_BG, corner_radius=8, border_width=1, border_color=BORDER_LIGHT)
                step_card.pack(fill="x", padx=16, pady=(4, 0))

                # Step Badge + Tag Line
                top_row = ctk.CTkFrame(step_card, fg_color="transparent")
                top_row.pack(fill="x", padx=10, pady=(6, 2))

                # Circular step number badge
                badge_lbl = ctk.CTkLabel(
                    top_row, text=f" {i+1} ",
                    font=ctk.CTkFont(size=10, weight="bold"),
                    fg_color=tag_col, text_color="#000000",
                    corner_radius=10
                )
                badge_lbl.pack(side="left")

                ctk.CTkLabel(
                    top_row, text=f"[{tag_name}]",
                    font=ctk.CTkFont(size=10, weight="bold"),
                    text_color=tag_col
                ).pack(side="left", padx=8)

                # Camera location & time
                cam_name = step.get("camera", f"Camera {i+1}")
                ctk.CTkLabel(
                    step_card, text=cam_name,
                    font=ctk.CTkFont(size=13, weight="bold"),
                    text_color=TEXT_LIGHT, anchor="w"
                ).pack(fill="x", padx=10, pady=(2, 1))

                vt = step.get("video_time", "")
                ts = step.get("timestamp", "").split(" ")[-1] if " " in step.get("timestamp", "") else step.get("timestamp", "")
                conf = int(step.get("confidence", 0.8) * 100)

                detail_txt = f"⏱ Video: {vt}   ·   🕒 Clock: {ts}   ·   Confidence: {conf}%"
                ctk.CTkLabel(
                    step_card, text=detail_txt,
                    font=ctk.CTkFont(size=10),
                    text_color=TEXT_DIM, anchor="w"
                ).pack(fill="x", padx=10, pady=(0, 6))

                # Downward Connector Arrow between steps
                if i < total_steps - 1:
                    conn_box = ctk.CTkFrame(flow_scroll, fg_color="transparent")
                    conn_box.pack(fill="x", pady=0)
                    ctk.CTkLabel(
                        conn_box, text="│\n▼",
                        font=ctk.CTkFont(size=11, weight="bold"),
                        text_color=ACCENT_CYAN
                    ).pack()

        # Bottom Bar: Summary & Action Buttons
        bot_bar = ctk.CTkFrame(modal, fg_color="transparent")
        bot_bar.pack(fill="x", padx=14, pady=(0, 14))

        ctk.CTkButton(
            bot_bar, text="Close",
            command=modal.destroy,
            fg_color=DARK_BG, hover_color=PANEL_BG,
            border_width=1, border_color="#555577",
            corner_radius=8, width=110, height=30
        ).pack(side="right")

        ctk.CTkButton(
            bot_bar, text="⬇ Export Reports (CSV+JSON)",
            command=self._export_timeline,
            fg_color=CARD_BG, hover_color=PANEL_BG,
            border_width=1, border_color=ACCENT_AMBER,
            corner_radius=8, height=30,
            font=ctk.CTkFont(size=11, weight="bold")
        ).pack(side="left")

    def _export_timeline(self):
        if not self.app.tracker.timeline:
            messagebox.showinfo("Export", "No sightings recorded yet to export.")
            return

        csv_path, json_path = self.app.tracker.export_to_csv_and_json()
        messagebox.showinfo(
            "Export Successful",
            f"Movement journey exported successfully!\n\nCSV:  {os.path.basename(csv_path)}\nJSON: {os.path.basename(json_path)}\n\nSaved in reports/ folder."
        )

    def _clear_timeline(self):
        name = self.app.left_panel.target_name_var.get().strip() or "Target Person"
        # 1. Reset LocationTracker state
        self.app.tracker.set_target(name)
        self._last_timeline_hash = None
        self._last_route_text = ""
        self._snap_cache.clear()

        # 2. Reset MapVisualizer animation & tracer state
        self.app.map_visualizer.tracer_progress = 0.0
        self.app.map_visualizer.dwell_counter = 0
        self.app.map_visualizer.current_step_info = "Waiting for sightings..."

        # 3. Wipe text labels & card widgets
        self.journey_route_label.configure(text="Waiting for sightings...")
        self.sightings_label.configure(text="Total Sightings: 0")
        self.time_since_label.configure(text="Last seen: —")
        self._render_sighting_cards([])
        self.app.center_grid.update_last_seen_banner()

        # 4. INSTANTLY redraw Mini Radar Map Canvas (Zero Delay!)
        try:
            mw = self.mini_map_canvas.winfo_width() or 290
            mh = self.mini_map_canvas.winfo_height() or 210
            cam_names = [s["location"] for s in self.app.video_engine.slots]
            self.app.map_visualizer.draw_map(
                self.mini_map_canvas, mw, mh,
                route=[], camera_names=cam_names,
                last_known={}, pulse_tick=self.app.pulse_tick, is_mini=True
            )
        except Exception:
            pass

        # 5. INSTANTLY redraw Full Map in Center Grid if present (Zero Delay!)
        if hasattr(self.app, "center_grid") and hasattr(self.app.center_grid, "render_full_map"):
            try:
                self.app.center_grid.render_full_map()
            except Exception:
                pass

        self.app.set_status("Timeline, sighting feed, and radar route cleared", color=TEXT_DIM)

    def _on_upload_blueprint(self):
        """Allows user to upload any custom floorplan image directly from the Right Panel."""
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Select Facility Floorplan / Blueprint Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.webp")]
        )
        if not path:
            return
        if self.app.map_visualizer.set_custom_blueprint(path):
            self.app.set_status(f"Custom Blueprint loaded: {os.path.basename(path)}", color=ACCENT_GREEN)
            self.update_view()
            if hasattr(self.app.center_grid, "render_full_map"):
                self.app.center_grid.render_full_map()
        else:
            self.app.set_status("Failed to load blueprint image file!", color=ACCENT_RED)

    def _on_load_demo_blueprint(self):
        """Loads bundled architectural facility demo floorplan."""
        demo_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "demo_floorplan.png")
        if not os.path.isfile(demo_path):
            self.app.set_status("Demo floorplan image not found in models/", color=ACCENT_RED)
            return
        if self.app.map_visualizer.set_custom_blueprint(demo_path):
            self.app.set_status("Demo Facility Floorplan loaded successfully!", color=ACCENT_GREEN)
            self.update_view()
            if hasattr(self.app.center_grid, "render_full_map"):
                self.app.center_grid.render_full_map()
        else:
            self.app.set_status("Failed to load demo floorplan image!", color=ACCENT_RED)

    def _on_clear_blueprint(self):
        """Restores map background to procedural cyber radar grid."""
        self.app.map_visualizer.clear_custom_blueprint()
        self.app.set_status("Blueprint restored to procedural radar grid", color=TEXT_DIM)
        self.update_view()
        if hasattr(self.app.center_grid, "render_full_map"):
            self.app.center_grid.render_full_map()
