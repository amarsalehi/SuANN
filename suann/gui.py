"""SuANN desktop simulator (PyQt5).

Drive the microrobot manually (sliders / joystick pad / arrow keys / WASD),
let the A* planner + pursuit controller take it to a clicked target, or load a
trained Stable-Baselines3 policy and watch it follow the A* waypoints.

Note: the coil glyphs and field arrows only visualize the commanded current
direction. The motion itself comes entirely from the learned SuANN network,
not from a magnetic-field solve.

Run:  python -m suann.gui [--model path/to/model_ANN_3.ckpt] [--policy path/to/policy.zip]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import deque

import numpy as np
from PyQt5 import QtGui, QtWidgets
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal

from .engine import SuANNEngine, default_model_path
from .env import HISTORY, build_observation
from .planner import AStarPlanner, DEFAULT_INFLATE, WAYPOINT_RADIUS, pursuit_current
from .policy import load_sb3_policy
from .world import (BOUND_X, BOUND_Y, GRID, MM_PER_PX, PRESET_TARGETS, REACHED_RADIUS,
                    ROBOT_RADIUS, START_POS, Obstacle, capillary_preset, maze_preset,
                    move_allowed, random_static_preset)


# --------------------------------------------------------------------------- #
#  Joystick pad widget (spring-to-center 2D current input)
# --------------------------------------------------------------------------- #
class JoystickPad(QtWidgets.QWidget):
    currentChanged = pyqtSignal(float, float)   # Ix, Iy in [-1, 1]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(150, 150)
        self.setToolTip("Drag to set (Ix, Iy). Releases back to zero.")
        self._ix, self._iy = 0.0, 0.0
        self._dragging = False
        self._enabled_input = True

    def set_input_enabled(self, on):
        self._enabled_input = on
        self.update()

    def set_value(self, ix, iy):
        self._ix = max(-1.0, min(1.0, ix))
        self._iy = max(-1.0, min(1.0, iy))
        self.update()

    def _from_pos(self, pos):
        cx, cy = self.width() / 2, self.height() / 2
        r = min(cx, cy) - 12
        ix = (pos.x() - cx) / r
        iy = -(pos.y() - cy) / r            # screen y down -> world y up
        m = math.hypot(ix, iy)
        if m > 1.0:
            ix, iy = ix / m, iy / m
        return max(-1, min(1, ix)), max(-1, min(1, iy))

    def mousePressEvent(self, e):
        if not self._enabled_input:
            return
        self._dragging = True
        self._ix, self._iy = self._from_pos(e.pos())
        self.currentChanged.emit(self._ix, self._iy)
        self.update()

    def mouseMoveEvent(self, e):
        if self._dragging and self._enabled_input:
            self._ix, self._iy = self._from_pos(e.pos())
            self.currentChanged.emit(self._ix, self._iy)
            self.update()

    def mouseReleaseEvent(self, e):
        if not self._enabled_input:
            return
        self._dragging = False
        self._ix, self._iy = 0.0, 0.0
        self.currentChanged.emit(0.0, 0.0)
        self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        cx, cy = self.width() / 2, self.height() / 2
        r = min(cx, cy) - 12
        p.setPen(QtGui.QPen(QtGui.QColor(90, 96, 110), 1))
        p.setBrush(QtGui.QColor(40, 44, 52))
        p.drawEllipse(QPointF(cx, cy), r, r)
        p.setPen(QtGui.QPen(QtGui.QColor(70, 76, 88), 1, Qt.DashLine))
        p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
        p.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r))
        kx = cx + self._ix * r
        ky = cy - self._iy * r
        p.setPen(QtGui.QPen(QtGui.QColor(120, 200, 255), 1.5))
        p.drawLine(QPointF(cx, cy), QPointF(kx, ky))
        col = QtGui.QColor(112, 173, 71) if self._enabled_input else QtGui.QColor(120, 120, 120)
        p.setBrush(col)
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(kx, ky), 9, 9)


# --------------------------------------------------------------------------- #
#  Tiny live plot of distance-to-target
# --------------------------------------------------------------------------- #
class Sparkline(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(90)
        self.data = []

    def push(self, v):
        self.data.append(v)
        if len(self.data) > 400:
            self.data = self.data[-400:]
        self.update()

    def clear(self):
        self.data = []
        self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor(30, 33, 40))
        if len(self.data) < 2:
            return
        w, h = self.width() - 8, self.height() - 8
        vmax = max(self.data) or 1.0
        pts = [QPointF(4 + w * i / (len(self.data) - 1), 4 + h * (1 - v / vmax))
               for i, v in enumerate(self.data)]
        p.setPen(QtGui.QPen(QtGui.QColor(112, 173, 71), 1.8))
        p.drawPolyline(QtGui.QPolygonF(pts))
        p.setPen(QtGui.QColor(150, 150, 150))
        p.drawText(6, 14, f"dist→target  (max {vmax:.0f}px)")


# --------------------------------------------------------------------------- #
#  Scene view (zoom / pan / click-to-place)
# --------------------------------------------------------------------------- #
class SceneView(QtWidgets.QGraphicsView):
    clickedWorld = pyqtSignal(float, float, object)   # x, y, QMouseEvent

    def __init__(self, scene):
        super().__init__(scene)
        self.setRenderHint(QtGui.QPainter.Antialiasing)
        self.setDragMode(QtWidgets.QGraphicsView.NoDrag)
        self.setBackgroundBrush(QtGui.QColor(22, 24, 29))
        self.setMouseTracking(True)
        self._panning = False
        self._pan_start = QPointF()

    def wheelEvent(self, e):
        f = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2
        self.scale(f, f)

    def mousePressEvent(self, e):
        if e.button() == Qt.RightButton or (e.button() == Qt.LeftButton and
                                            e.modifiers() & Qt.ShiftModifier):
            self._panning = True
            self._pan_start = e.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() == Qt.LeftButton:
            sp = self.mapToScene(e.pos())
            self.clickedWorld.emit(sp.x(), GRID - sp.y(), e)   # scene y -> world y
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._panning:
            d = e.pos() - self._pan_start
            self._pan_start = e.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            return
        super().mouseReleaseEvent(e)


# --------------------------------------------------------------------------- #
#  Main window
# --------------------------------------------------------------------------- #
def w2s(x, y):
    """World (origin bottom-left, y up) -> scene (origin top-left, y down)."""
    return x, GRID - y


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, engine, policy=None, policy_name=""):
        super().__init__()
        self.engine = engine
        self.setWindowTitle("SuANN Microrobot Simulator")
        self.resize(1280, 820)

        # ----- state -----
        self.pos = list(START_POS)
        self.Ix, self.Iy = 0.0, 0.0
        self.step_count = 0
        self.last_d = (0.0, 0.0)
        self.hist = deque([(0.0, 0.0)] * HISTORY, maxlen=HISTORY)
        self.trail = [tuple(self.pos)]
        self.obstacles = []
        self.target = None
        self.reached = False
        self.mode = "manual"             # 'manual' | 'auto' | 'rl'
        self.collide_obstacles = True
        self.keys_down = set()
        self.policy, self.policy_name = policy, policy_name

        # planner
        self.planner = AStarPlanner(cell=4)
        self.path = []
        self.wp_index = 0
        self.replan_every = 12
        self.path_dirty = True

        self._build_scene()
        self._build_docks()
        self._build_toolbar()
        self._build_statusbar()
        self._apply_dark_theme()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.set_rate(20)               # Hz
        self.running = False

        self._redraw_static()
        self._update_robot_items()
        self._update_field_items()
        self._update_policy_label()
        self._refresh_telemetry()
        self.setFocusPolicy(Qt.StrongFocus)

    # ----------------------------------------------------------------- scene
    def _build_scene(self):
        margin = 130
        self.scene = QtWidgets.QGraphicsScene(-margin, -margin, GRID + 2 * margin, GRID + 2 * margin)
        self.view = SceneView(self.scene)
        self.view.clickedWorld.connect(self._on_scene_click)
        self.setCentralWidget(self.view)

        self.static_group = QtWidgets.QGraphicsItemGroup()
        self.field_group = QtWidgets.QGraphicsItemGroup()
        self.obstacle_group = QtWidgets.QGraphicsItemGroup()
        self.path_item = QtWidgets.QGraphicsPathItem()
        self.trail_item = QtWidgets.QGraphicsPathItem()
        for g in (self.static_group, self.field_group, self.obstacle_group,
                  self.path_item, self.trail_item):
            self.scene.addItem(g)

        self.path_item.setPen(QtGui.QPen(QtGui.QColor(255, 196, 0), 2, Qt.DashLine))
        self.trail_item.setPen(QtGui.QPen(QtGui.QColor(80, 170, 250, 180), 1.6))

        self.target_item = self.scene.addEllipse(-7, -7, 14, 14,
                                                 QtGui.QPen(QtGui.QColor(255, 90, 90), 2),
                                                 QtGui.QBrush(QtGui.QColor(255, 90, 90, 60)))
        self.target_item.setVisible(False)

        self.robot_item = self.scene.addEllipse(
            -ROBOT_RADIUS, -ROBOT_RADIUS, 2 * ROBOT_RADIUS, 2 * ROBOT_RADIUS,
            QtGui.QPen(QtGui.QColor(120, 220, 255), 1.5),
            QtGui.QBrush(QtGui.QColor(112, 173, 71)))
        self.robot_item.setZValue(10)
        self.heading_item = self.scene.addLine(0, 0, 0, 0, QtGui.QPen(QtGui.QColor(255, 255, 255), 1.5))
        self.heading_item.setZValue(11)
        self.view.fitInView(QRectF(-40, -40, GRID + 80, GRID + 80), Qt.KeepAspectRatio)

    def _redraw_static(self):
        for it in list(self.static_group.childItems()):
            self.scene.removeItem(it)
        pen = QtGui.QPen(QtGui.QColor(150, 156, 168), 2)
        x0, y0 = w2s(BOUND_X[0], BOUND_Y[1])     # top-left corner in scene
        rect = self.scene.addRect(x0, y0, BOUND_X[1] - BOUND_X[0], BOUND_Y[1] - BOUND_Y[0], pen,
                                  QtGui.QBrush(QtGui.QColor(34, 38, 46)))
        self.static_group.addToGroup(rect)
        # coils (4 stylized glyphs around the workspace)
        self.coil_items = {}
        coil_specs = {
            "x+": (GRID + 55, GRID / 2, 0),
            "x-": (-55, GRID / 2, 0),
            "y+": (GRID / 2, GRID + 55, 90),   # world coords: top of the workspace
            "y-": (GRID / 2, -55, 90),         # bottom
        }
        for key, (wx, wy, rot) in coil_specs.items():
            sx, sy = w2s(wx, wy)
            grp = QtWidgets.QGraphicsItemGroup()
            for rr in (20, 27, 34):
                e = QtWidgets.QGraphicsEllipseItem(-rr, -rr * 0.55, 2 * rr, rr * 1.1)
                e.setPen(QtGui.QPen(QtGui.QColor(150, 110, 70), 2))
                grp.addToGroup(e)
            grp.setRotation(rot)
            grp.setPos(sx, sy)
            self.static_group.addToGroup(grp)
            self.coil_items[key] = grp

    # --------------------------------------------------------------- field viz
    def _update_field_items(self):
        for it in list(self.field_group.childItems()):
            self.scene.removeItem(it)
        mag = math.hypot(self.Ix, self.Iy)
        glow = {"x+": max(0, self.Ix), "x-": max(0, -self.Ix),
                "y+": max(0, self.Iy), "y-": max(0, -self.Iy)}
        for key, grp in self.coil_items.items():
            g = glow[key]
            col = QtGui.QColor(int(150 + 80 * g), int(110 + 100 * g), int(70 + 40 * g))
            for e in grp.childItems():
                e.setPen(QtGui.QPen(col, 2 + 2 * g))
        if mag < 1e-3:
            return
        ux, uy = self.Ix / mag, self.Iy / mag
        step = GRID / 9
        col = QtGui.QColor(90, 150, 220, int(60 + 150 * min(1, mag)))
        ln = 18 * min(1, mag)
        for gx in np.arange(step / 2, GRID, step):
            for gy in np.arange(step / 2, GRID, step):
                sx, sy = w2s(gx, gy)
                ex, ey = w2s(gx + ux * ln, gy + uy * ln)
                self.field_group.addToGroup(self.scene.addLine(sx, sy, ex, ey, QtGui.QPen(col, 1.4)))
                ang = math.atan2(ey - sy, ex - sx)
                for da in (math.radians(150), math.radians(-150)):
                    hx = ex + 5 * math.cos(ang + da)
                    hy = ey + 5 * math.sin(ang + da)
                    self.field_group.addToGroup(self.scene.addLine(ex, ey, hx, hy, QtGui.QPen(col, 1.4)))

    # ------------------------------------------------------------ obstacles UI
    def _redraw_obstacles(self):
        for it in list(self.obstacle_group.childItems()):
            self.scene.removeItem(it)
        pen = QtGui.QPen(QtGui.QColor(70, 74, 84), 1)
        brush = QtGui.QBrush(QtGui.QColor(120, 128, 140))
        for ob in self.obstacles:
            if ob.kind == "circle":
                sx, sy = w2s(ob.cx, ob.cy)
                it = self.scene.addEllipse(sx - ob.a, sy - ob.a, 2 * ob.a, 2 * ob.a, pen, brush)
            else:
                sx, sy = w2s(ob.cx - ob.a, ob.cy + ob.b)   # top-left
                it = self.scene.addRect(sx, sy, 2 * ob.a, 2 * ob.b, pen, brush)
            self.obstacle_group.addToGroup(it)
        self.path_dirty = True

    # --------------------------------------------------------------- robot draw
    def _update_robot_items(self):
        sx, sy = w2s(*self.pos)
        self.robot_item.setPos(sx, sy)
        dx, dy = self.last_d
        m = math.hypot(dx, dy)
        if m > 1e-3:
            ex, ey = w2s(self.pos[0] + dx / m * ROBOT_RADIUS * 1.8, self.pos[1] + dy / m * ROBOT_RADIUS * 1.8)
            self.heading_item.setLine(sx, sy, ex, ey)
        else:
            self.heading_item.setLine(sx, sy, sx, sy)
        path = QtGui.QPainterPath()
        if self.trail:
            path.moveTo(*w2s(*self.trail[0]))
            for p in self.trail[1:]:
                path.lineTo(*w2s(*p))
        self.trail_item.setPath(path)

    def _draw_path(self):
        path = QtGui.QPainterPath()
        for it in list(self.path_item.childItems()):
            self.scene.removeItem(it)
        if self.path:
            path.moveTo(*w2s(*self.path[0]))
            for p in self.path[1:]:
                path.lineTo(*w2s(*p))
            for p in self.path:
                sx, sy = w2s(*p)
                m = self.scene.addRect(sx - 3, sy - 3, 6, 6,
                                       QtGui.QPen(QtGui.QColor(255, 196, 0), 1),
                                       QtGui.QBrush(QtGui.QColor(255, 196, 0, 120)))
                m.setParentItem(self.path_item)
        self.path_item.setPath(path)

    # ----------------------------------------------------------------- docks
    def _build_docks(self):
        dock = QtWidgets.QDockWidget("Control", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)

        # mode
        gb_mode = QtWidgets.QGroupBox("Mode")
        ml = QtWidgets.QGridLayout(gb_mode)
        self.rb_manual = QtWidgets.QRadioButton("Manual drive")
        self.rb_auto = QtWidgets.QRadioButton("A* + pursuit")
        self.rb_rl = QtWidgets.QRadioButton("RL policy + A*")
        self.rb_manual.setChecked(True)
        for rb in (self.rb_manual, self.rb_auto, self.rb_rl):
            rb.toggled.connect(self._on_mode_change)
        ml.addWidget(self.rb_manual, 0, 0)
        ml.addWidget(self.rb_auto, 0, 1)
        ml.addWidget(self.rb_rl, 1, 0)
        b_pol = QtWidgets.QPushButton("Load policy…")
        b_pol.setToolTip("Load a Stable-Baselines3 model (.zip) trained on SuANN/Microrobot-v0")
        b_pol.clicked.connect(self._load_policy_dialog)
        ml.addWidget(b_pol, 1, 1)
        self.lb_policy = QtWidgets.QLabel()
        self.lb_policy.setStyleSheet("color:#999;")
        ml.addWidget(self.lb_policy, 2, 0, 1, 2)
        lay.addWidget(gb_mode)

        # currents
        gb_cur = QtWidgets.QGroupBox("Coil currents  (Ix, Iy ∈ [-1, 1])")
        cl = QtWidgets.QGridLayout(gb_cur)
        self.sl_ix = self._slider()
        self.sl_iy = self._slider()
        self.sl_ix.valueChanged.connect(lambda v: self._set_current(v / 100.0, self.Iy, src="slider"))
        self.sl_iy.valueChanged.connect(lambda v: self._set_current(self.Ix, v / 100.0, src="slider"))
        self.lb_ix = QtWidgets.QLabel("Ix +0.00")
        self.lb_iy = QtWidgets.QLabel("Iy +0.00")
        cl.addWidget(self.lb_ix, 0, 0); cl.addWidget(self.sl_ix, 0, 1)
        cl.addWidget(self.lb_iy, 1, 0); cl.addWidget(self.sl_iy, 1, 1)
        self.pad = JoystickPad()
        self.pad.currentChanged.connect(lambda ix, iy: self._set_current(ix, iy, src="pad"))
        padbox = QtWidgets.QHBoxLayout(); padbox.addStretch(); padbox.addWidget(self.pad); padbox.addStretch()
        cl.addLayout(padbox, 2, 0, 1, 2)
        cl.addWidget(QtWidgets.QLabel("Tip: arrow keys / WASD also drive."), 3, 0, 1, 2)
        lay.addWidget(gb_cur)

        # target
        gb_t = QtWidgets.QGroupBox("Target")
        tl = QtWidgets.QGridLayout(gb_t)
        self.cmb_target = QtWidgets.QComboBox()
        self.cmb_target.addItem("— click scene to place —")
        for i, (x, y) in enumerate(PRESET_TARGETS):
            self.cmb_target.addItem(f"Preset {i+1}: ({x}, {y})")
        self.cmb_target.currentIndexChanged.connect(self._on_target_combo)
        btn_clear_t = QtWidgets.QPushButton("Clear target")
        btn_clear_t.clicked.connect(self._clear_target)
        tl.addWidget(self.cmb_target, 0, 0, 1, 2)
        tl.addWidget(btn_clear_t, 1, 0, 1, 2)
        lay.addWidget(gb_t)

        # obstacles
        gb_o = QtWidgets.QGroupBox("Obstacles")
        ol = QtWidgets.QGridLayout(gb_o)
        self.chk_place = QtWidgets.QCheckBox("Click scene to add / Ctrl-click to remove")
        self.chk_collide = QtWidgets.QCheckBox("Block robot on obstacle contact")
        self.chk_collide.setChecked(True)
        self.chk_collide.toggled.connect(lambda v: setattr(self, "collide_obstacles", v))
        b_maze = QtWidgets.QPushButton("Maze")
        b_cap = QtWidgets.QPushButton("Capillary")
        b_rnd = QtWidgets.QPushButton("Random")
        b_clr = QtWidgets.QPushButton("Clear")
        b_maze.clicked.connect(lambda: self._load_obstacles(maze_preset()))
        b_cap.clicked.connect(lambda: self._load_obstacles(capillary_preset()))
        b_rnd.clicked.connect(lambda: self._load_obstacles(random_static_preset()))
        b_clr.clicked.connect(lambda: self._load_obstacles([]))
        ol.addWidget(self.chk_place, 0, 0, 1, 4)
        ol.addWidget(self.chk_collide, 1, 0, 1, 4)
        ol.addWidget(b_maze, 2, 0); ol.addWidget(b_cap, 2, 1)
        ol.addWidget(b_rnd, 2, 2); ol.addWidget(b_clr, 2, 3)
        lay.addWidget(gb_o)

        # sim options
        gb_s = QtWidgets.QGroupBox("Simulation")
        sl = QtWidgets.QGridLayout(gb_s)
        sl.addWidget(QtWidgets.QLabel("Rate (Hz)"), 0, 0)
        self.spin_rate = QtWidgets.QSpinBox(); self.spin_rate.setRange(1, 120); self.spin_rate.setValue(20)
        self.spin_rate.valueChanged.connect(self.set_rate)
        sl.addWidget(self.spin_rate, 0, 1)
        self.chk_trail = QtWidgets.QCheckBox("Show trail"); self.chk_trail.setChecked(True)
        self.chk_trail.toggled.connect(lambda v: self.trail_item.setVisible(v))
        self.chk_field = QtWidgets.QCheckBox("Show field / coils"); self.chk_field.setChecked(True)
        self.chk_field.toggled.connect(self._toggle_field)
        sl.addWidget(self.chk_trail, 1, 0); sl.addWidget(self.chk_field, 1, 1)
        b_cleartrail = QtWidgets.QPushButton("Clear trail")
        b_cleartrail.clicked.connect(self._clear_trail)
        sl.addWidget(b_cleartrail, 2, 0, 1, 2)
        lay.addWidget(gb_s)

        lay.addStretch()
        dock.setWidget(w)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

        # ---- right: telemetry ----
        rdock = QtWidgets.QDockWidget("Inspector", self)
        rw = QtWidgets.QWidget(); rl = QtWidgets.QVBoxLayout(rw)
        self.telemetry = QtWidgets.QLabel()
        self.telemetry.setTextFormat(Qt.RichText)
        self.telemetry.setAlignment(Qt.AlignTop)
        rl.addWidget(self.telemetry)
        rl.addWidget(QtWidgets.QLabel("Distance to target"))
        self.spark = Sparkline()
        rl.addWidget(self.spark)
        rl.addStretch()
        rdock.setWidget(rw)
        self.addDockWidget(Qt.RightDockWidgetArea, rdock)

    def _slider(self):
        s = QtWidgets.QSlider(Qt.Horizontal)
        s.setMinimum(-100); s.setMaximum(100); s.setValue(0)
        return s

    # --------------------------------------------------------------- toolbar
    def _build_toolbar(self):
        tb = self.addToolBar("Sim")
        tb.setMovable(False)
        style = self.style()
        self.act_play = tb.addAction(style.standardIcon(QtWidgets.QStyle.SP_MediaPlay), "Play")
        self.act_pause = tb.addAction(style.standardIcon(QtWidgets.QStyle.SP_MediaPause), "Pause")
        self.act_step = tb.addAction(style.standardIcon(QtWidgets.QStyle.SP_MediaSkipForward), "Step")
        self.act_reset = tb.addAction(style.standardIcon(QtWidgets.QStyle.SP_BrowserReload), "Reset")
        self.act_play.triggered.connect(self.play)
        self.act_pause.triggered.connect(self.pause)
        self.act_step.triggered.connect(lambda: self._tick(single=True))
        self.act_reset.triggered.connect(self.reset)
        tb.addSeparator()
        self.act_fit = tb.addAction("Fit view")
        self.act_fit.triggered.connect(
            lambda: self.view.fitInView(QRectF(-40, -40, GRID + 80, GRID + 80), Qt.KeepAspectRatio))

    def _build_statusbar(self):
        self.status = self.statusBar()
        self.status.showMessage("Ready.  Left-click: place target/obstacle  ·  "
                                "Shift+drag or right-drag: pan  ·  wheel: zoom")

    # ----------------------------------------------------------------- theme
    def _apply_dark_theme(self):
        QtWidgets.QApplication.setStyle("Fusion")
        pal = QtGui.QPalette()
        pal.setColor(QtGui.QPalette.Window, QtGui.QColor(37, 40, 47))
        pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor(220, 223, 228))
        pal.setColor(QtGui.QPalette.Base, QtGui.QColor(30, 33, 40))
        pal.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(45, 49, 58))
        pal.setColor(QtGui.QPalette.Text, QtGui.QColor(220, 223, 228))
        pal.setColor(QtGui.QPalette.Button, QtGui.QColor(53, 57, 66))
        pal.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(225, 228, 233))
        pal.setColor(QtGui.QPalette.Highlight, QtGui.QColor(74, 144, 226))
        pal.setColor(QtGui.QPalette.HighlightedText, Qt.white)
        QtWidgets.QApplication.instance().setPalette(pal)

    # =================================================================== logic
    def set_rate(self, hz):
        self._rate = hz
        if hasattr(self, "timer"):
            self.timer.setInterval(int(1000 / hz))

    def play(self):
        if self.mode == "rl" and self.policy is None:
            self.status.showMessage("Load a policy first (Mode → Load policy…).")
            return
        if not self.running:
            self.running = True
            self.timer.start()
            self.status.showMessage("Running…")

    def pause(self):
        self.running = False
        self.timer.stop()
        self.status.showMessage("Paused.")

    def reset(self):
        self.pause()
        self.pos = list(START_POS)
        self.step_count = 0
        self.last_d = (0.0, 0.0)
        self.hist = deque([(0.0, 0.0)] * HISTORY, maxlen=HISTORY)
        self.trail = [tuple(self.pos)]
        self.reached = False
        self.path, self.wp_index, self.path_dirty = [], 0, True
        self._set_current(0.0, 0.0, src="reset")
        self.spark.clear()
        self._draw_path()
        self._update_robot_items()
        self._refresh_telemetry()
        self.status.showMessage("Reset to start (300, 300).")

    def _clear_trail(self):
        self.trail = [tuple(self.pos)]
        self._update_robot_items()

    def _toggle_field(self, on):
        self.field_group.setVisible(on)
        for grp in self.coil_items.values():
            grp.setVisible(on)

    def _on_mode_change(self):
        if self.rb_manual.isChecked():
            self.mode = "manual"
        elif self.rb_auto.isChecked():
            self.mode = "auto"
        else:
            self.mode = "rl"
        manual = self.mode == "manual"
        self.sl_ix.setEnabled(manual)
        self.sl_iy.setEnabled(manual)
        self.pad.set_input_enabled(manual)
        if not manual:
            self.path_dirty = True
        if self.mode == "rl" and self.policy is None:
            self.status.showMessage("RL mode: load a trained policy (.zip) with 'Load policy…'.")
        self._refresh_telemetry()

    # ----- policy -----
    def _update_policy_label(self):
        self.lb_policy.setText(f"policy: {self.policy_name}" if self.policy is not None else "policy: none loaded")

    def _load_policy_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load trained policy", "",
                                                        "Stable-Baselines3 model (*.zip)")
        if not path:
            return
        try:
            self.policy, algo = load_sb3_policy(path)
            self.policy_name = f"{algo} · {os.path.basename(path)}"
            self.status.showMessage(f"Loaded {self.policy_name}")
            self.rb_rl.setChecked(True)
        except Exception as ex:
            QtWidgets.QMessageBox.critical(self, "Policy load error", str(ex))
        self._update_policy_label()

    def _set_current(self, ix, iy, src="api"):
        self.Ix = max(-1.0, min(1.0, float(ix)))
        self.Iy = max(-1.0, min(1.0, float(iy)))
        if src != "slider":
            self.sl_ix.blockSignals(True); self.sl_iy.blockSignals(True)
            self.sl_ix.setValue(int(self.Ix * 100)); self.sl_iy.setValue(int(self.Iy * 100))
            self.sl_ix.blockSignals(False); self.sl_iy.blockSignals(False)
        if src != "pad":
            self.pad.set_value(self.Ix, self.Iy)
        self.lb_ix.setText(f"Ix {self.Ix:+.2f}")
        self.lb_iy.setText(f"Iy {self.Iy:+.2f}")
        self._update_field_items()
        if not self.running:
            self._refresh_telemetry()

    # ----- targets / obstacles via scene clicks -----
    def _on_scene_click(self, x, y, e):
        if self.chk_place.isChecked():
            if e.modifiers() & Qt.ControlModifier:
                self.obstacles = [o for o in self.obstacles if not o.contains(x, y, 2)]
            else:
                if math.hypot(x - self.pos[0], y - self.pos[1]) > ROBOT_RADIUS + 24:
                    self.obstacles.append(Obstacle("circle", x, y, 22))
                else:
                    self.status.showMessage("Cannot place an obstacle on the robot.")
            self._redraw_obstacles()
        else:
            self._set_target(x, y)

    def _set_target(self, x, y):
        x = max(BOUND_X[0], min(BOUND_X[1], x))
        y = max(BOUND_Y[0], min(BOUND_Y[1], y))
        self.target = (x, y)
        self.reached = False
        sx, sy = w2s(x, y)
        self.target_item.setPos(sx, sy)
        self.target_item.setVisible(True)
        self.path_dirty = True
        self._refresh_telemetry()

    def _clear_target(self):
        self.target = None
        self.target_item.setVisible(False)
        self.path = []
        self._draw_path()
        self.cmb_target.blockSignals(True); self.cmb_target.setCurrentIndex(0); self.cmb_target.blockSignals(False)
        self._refresh_telemetry()

    def _on_target_combo(self, idx):
        if idx == 0:
            return
        self._set_target(*PRESET_TARGETS[idx - 1])

    def _load_obstacles(self, obs):
        # Never keep an obstacle on top of the robot, or it would start trapped.
        obs = [o for o in obs if not o.contains(self.pos[0], self.pos[1], margin=ROBOT_RADIUS + 4)]
        self.obstacles = obs
        self._redraw_obstacles()
        self.status.showMessage(f"{len(obs)} obstacle(s) loaded.")

    # ----- planning -----
    def _replan(self):
        if self.target is None:
            self.path = []
            return
        self.planner.build(self.obstacles, inflate=DEFAULT_INFLATE)
        self.path = self.planner.plan(tuple(self.pos), self.target)
        self.wp_index = 0
        self.path_dirty = False
        self._draw_path()
        if not self.path:
            self.status.showMessage("A*: no path found (target blocked?).")

    def _current_waypoint(self):
        if self.target is None:
            return None
        if self.path_dirty or not self.path or self.step_count % self.replan_every == 0:
            self._replan()
        if not self.path:
            return None
        while self.wp_index < len(self.path) - 1:
            wx, wy = self.path[self.wp_index]
            if math.hypot(wx - self.pos[0], wy - self.pos[1]) < WAYPOINT_RADIUS:
                self.wp_index += 1
            else:
                break
        return self.path[self.wp_index]

    def _policy_current(self, waypoint):
        if waypoint is None or self.policy is None:
            return 0.0, 0.0
        obs = build_observation(self.hist, self.pos, waypoint)
        action, _ = self.policy.predict(obs, deterministic=True)
        return float(action[0]), float(action[1])

    # ----- the simulation tick -----
    def _tick(self, single=False):
        if self.reached and not single:
            return
        if self.mode == "auto":
            self._set_current(*pursuit_current(self.pos, self._current_waypoint()), src="auto")
        elif self.mode == "rl":
            self._set_current(*self._policy_current(self._current_waypoint()), src="auto")
        # In manual mode the current is sticky: it is set by the sliders / pad /
        # keyboard via _set_current and simply held here until changed.

        dx, dy = self.engine.displacement(self.Ix, self.Iy)
        self.last_d = (dx, dy)
        nx, ny = self.pos[0] + dx, self.pos[1] + dy
        if move_allowed(self.pos, (nx, ny), self.obstacles, self.collide_obstacles):
            self.pos = [nx, ny]
            self.trail.append(tuple(self.pos))
            self.hist.appendleft((dx, dy))
        else:
            self.hist.appendleft((0.0, 0.0))
        self.step_count += 1

        if self.target is not None:
            d = math.hypot(self.target[0] - self.pos[0], self.target[1] - self.pos[1])
            self.spark.push(d)
            if d < REACHED_RADIUS and not self.reached:
                self.reached = True
                self.pause()
                self.status.showMessage(f"Target reached in {self.step_count} steps (dist {d:.1f} px).")
        self._update_robot_items()
        self._refresh_telemetry()

    # ----- keyboard driving -----
    def keyPressEvent(self, e):
        if not e.isAutoRepeat():
            self.keys_down.add(e.key())
            if self.mode == "manual":
                self._read_keys()
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat():
            self.keys_down.discard(e.key())
            if self.mode == "manual":
                self._read_keys()
        super().keyReleaseEvent(e)

    def _read_keys(self):
        if self.mode != "manual":
            return
        ix = iy = 0.0
        if Qt.Key_Left in self.keys_down or Qt.Key_A in self.keys_down: ix -= 1
        if Qt.Key_Right in self.keys_down or Qt.Key_D in self.keys_down: ix += 1
        if Qt.Key_Up in self.keys_down or Qt.Key_W in self.keys_down: iy += 1
        if Qt.Key_Down in self.keys_down or Qt.Key_S in self.keys_down: iy -= 1
        if self.keys_down & {Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down,
                             Qt.Key_A, Qt.Key_D, Qt.Key_W, Qt.Key_S}:
            self._set_current(ix, iy, src="keys")
        elif not self.pad._dragging:
            self._set_current(0.0, 0.0, src="keys")

    # ----- telemetry panel -----
    def _refresh_telemetry(self):
        x, y = self.pos
        xmm, ymm = x * MM_PER_PX, y * MM_PER_PX
        dx, dy = self.last_d
        speed = math.hypot(dx, dy)
        tgt = "—"
        dist = "—"
        if self.target:
            tgt = f"({self.target[0]:.0f}, {self.target[1]:.0f}) px"
            dist = f"{math.hypot(self.target[0]-x, self.target[1]-y):.1f} px"
        status = "REACHED" if self.reached else {"manual": "MANUAL", "auto": "A* + PURSUIT", "rl": "RL POLICY + A*"}[self.mode]
        html = f"""
        <div style="font-family:Consolas,monospace; font-size:12px; line-height:1.6;">
        <b style="color:#7fb45e;">STATE: {status}</b><br>
        <b>Currents</b><br>
        &nbsp;Ix = {self.Ix:+.3f}<br>
        &nbsp;Iy = {self.Iy:+.3f}<br>
        <b>Position</b><br>
        &nbsp;X = {x:7.2f} px&nbsp;&nbsp;({xmm:6.3f} mm)<br>
        &nbsp;Y = {y:7.2f} px&nbsp;&nbsp;({ymm:6.3f} mm)<br>
        <b>Last displacement</b><br>
        &nbsp;Δx = {dx:+.3f} px<br>
        &nbsp;Δy = {dy:+.3f} px<br>
        &nbsp;|v| = {speed:.3f} px/step<br>
        <b>Target</b> {tgt}<br>
        &nbsp;distance = {dist}<br>
        <b>Step</b> {self.step_count}<br>
        <b>Obstacles</b> {len(self.obstacles)}<br>
        <span style="color:#888;">scale: 1 px = {MM_PER_PX*1000:.1f} µm</span>
        </div>"""
        self.telemetry.setText(html)


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #
def find_model(cli_path=None):
    """Checkpoint search order: --model, bundled model, current directory, PyInstaller bundle."""
    cands = [cli_path, default_model_path(), os.path.join(os.getcwd(), "model_ANN_3.ckpt")]
    if getattr(sys, "frozen", False):
        base = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
        cands.append(os.path.join(base, "model_ANN_3.ckpt"))
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="SuANN microrobot simulator (GUI)")
    ap.add_argument("--model", default=None, help="path to the SuANN checkpoint (default: bundled model_ANN_3.ckpt)")
    ap.add_argument("--policy", default=None, help="optional Stable-Baselines3 policy (.zip) to load at start")
    args, _ = ap.parse_known_args(argv)

    app = QtWidgets.QApplication(sys.argv)
    path = find_model(args.model)
    if path is None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            None, "Locate model_ANN_3.ckpt", "", "Checkpoint (*.ckpt *.pt *.pth)")
        if not path:
            QtWidgets.QMessageBox.critical(None, "No model", "model_ANN_3.ckpt is required.")
            return 1
    try:
        engine = SuANNEngine(path)
    except Exception as ex:
        QtWidgets.QMessageBox.critical(None, "Load error", f"Could not load model:\n{ex}")
        return 1

    policy, name = None, ""
    if args.policy:
        try:
            policy, algo = load_sb3_policy(args.policy)
            name = f"{algo} · {os.path.basename(args.policy)}"
        except Exception as ex:
            QtWidgets.QMessageBox.warning(None, "Policy load error", str(ex))

    win = MainWindow(engine, policy, name)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
