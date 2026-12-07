# Лабораторная работа №12. Построение поверхностей Безье и Ду-Сабина.
# Требуются: Python 3, PyQt6, numpy.
import sys
from math import comb
import numpy as np
from PyQt6.QtCore import Qt, QPointF
from PyQt6.QtGui import QPainter, QPen, QBrush, QColor, QFont, QPolygonF
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QSpinBox, QPushButton, QCheckBox
)

BEZIER = 0
DOO_SABIN = 1

# Расстояние от камеры до центра сцены (для перспективной проекции).
CAMERA = 6.0


def make_grid(rows, cols):
    """Создаёт массив исходных вершин rows x cols: сетка в плоскости XY с рельефом по оси Z."""
    xs = np.linspace(-1.0, 1.0, cols)
    ys = np.linspace(-1.0, 1.0, rows)
    grid = np.zeros((rows, cols, 3))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            z = 0.8 * np.exp(-1.5 * (x * x + y * y)) + 0.35 * np.sin(2.2 * x) * np.cos(2.2 * y) - 0.2
            grid[i, j] = (x, y, z)
    return grid


def grid_faces(rows, cols):
    """Четырёхугольные грани сетки rows x cols; вершина (i, j) имеет номер i * cols + j."""
    faces = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a = i * cols + j
            faces.append([a, a + 1, a + cols + 1, a + cols])
    return faces


# ---------------------------------------------------------------- поверхность Безье
def bernstein(n, t):
    """Полиномы Бернштейна b_{i,n}(t) для i = 0..n; результат имеет размер (n + 1, len(t))."""
    t = np.asarray(t, dtype=float)
    return np.array([comb(n, i) * t ** i * (1.0 - t) ** (n - i) for i in range(n + 1)])


def bezier_surface(grid, count):
    """Точки поверхности p(u, v) = sum P_ij b_in(u) b_jm(v) на сетке (count + 1) x (count + 1)."""
    rows, cols, _ = grid.shape
    u = np.linspace(0.0, 1.0, count + 1)
    v = np.linspace(0.0, 1.0, count + 1)
    bu = bernstein(rows - 1, u)
    bv = bernstein(cols - 1, v)
    return np.einsum("iu,jv,ijk->uvk", bu, bv, grid)


# ---------------------------------------------------------------- поверхность Ду-Сабина
def face_points(vertices, faces):
    """Точки граней: для каждой вершины грани берётся среднее арифметическое самой вершины,
    середин двух её рёбер и центра грани. Возвращает точки и словарь (грань, позиция) -> номер."""
    points = []
    index = {}
    for f, face in enumerate(faces):
        pts = vertices[face]
        k = len(face)
        centre = pts.mean(axis=0)
        for j in range(k):
            prev_mid = 0.5 * (pts[j - 1] + pts[j])
            next_mid = 0.5 * (pts[j] + pts[(j + 1) % k])
            index[(f, j)] = len(points)
            points.append((pts[j] + prev_mid + next_mid + centre) / 4.0)
    return np.array(points), index


def vertex_ring(v, faces, edge_faces, vertex_faces):
    """Грани вокруг вершины v в циклическом порядке; для граничной вершины возвращает None."""
    first = vertex_faces[v][0][0]
    cur = first
    face = faces[cur]
    back = face[(face.index(v) - 1) % len(face)]
    ring = [cur]
    for _ in range(len(faces) + 1):
        face = faces[cur]
        j = face.index(v)
        neighbours = (face[(j - 1) % len(face)], face[(j + 1) % len(face)])
        out = neighbours[1] if neighbours[0] == back else neighbours[0]
        owners = edge_faces[(min(v, out), max(v, out))]
        others = [g for g, _ in owners if g != cur]
        if not others:
            return None
        nxt = others[0]
        if nxt == first:
            return ring
        ring.append(nxt)
        back = out
        cur = nxt
    return None


def doo_sabin_step(vertices, faces):
    """Одно уточнение Ду-Сабина. Возвращает новые точки и грани трёх видов:
    F - по точкам одной грани, E - вдоль общего ребра, V - вокруг общей вершины."""
    points, index = face_points(vertices, faces)

    f_faces = [[index[(f, j)] for j in range(len(face))] for f, face in enumerate(faces)]

    edge_faces = {}
    vertex_faces = {}
    for f, face in enumerate(faces):
        k = len(face)
        for j in range(k):
            a = face[j]
            b = face[(j + 1) % k]
            edge_faces.setdefault((min(a, b), max(a, b)), []).append((f, j))
            vertex_faces.setdefault(a, []).append((f, j))

    # Для каждого внутреннего ребра соединяются точки двух смежных граней.
    e_faces = []
    for (a, b), owners in edge_faces.items():
        if len(owners) == 2:
            f = owners[0][0]
            g = owners[1][0]
            e_faces.append([index[(f, faces[f].index(a))], index[(f, faces[f].index(b))],
                            index[(g, faces[g].index(b))], index[(g, faces[g].index(a))]])

    # Для каждой внутренней вершины соединяются точки смежных с ней граней.
    v_faces = []
    for v in vertex_faces:
        ring = vertex_ring(v, faces, edge_faces, vertex_faces)
        if ring:
            v_faces.append([index[(g, faces[g].index(v))] for g in ring])

    return points, f_faces, e_faces, v_faces


def doo_sabin_run(vertices, faces, iterations, stage=4):
    """Выполняет iterations уточнений; последнее выполняется до этапа stage:
    1 - точки граней, 2 - добавляются грани F, 3 - грани E, 4 - грани V (уточнение завершено).
    Возвращает сетку перед последним уточнением и результат последнего уточнения."""
    base_v = vertices
    base_f = faces
    for _ in range(iterations - 1):
        pts, f_faces, e_faces, v_faces = doo_sabin_step(base_v, base_f)
        base_v = pts
        base_f = f_faces + e_faces + v_faces
    pts, f_faces, e_faces, v_faces = doo_sabin_step(base_v, base_f)
    parts = [[], f_faces, f_faces + e_faces, f_faces + e_faces + v_faces][stage - 1]
    return base_v, base_f, pts, parts


def face_construction(vertices, faces, f):
    """Расчёт точек грани f: центр грани, середины рёбер и новая точка для каждой вершины."""
    face = faces[f]
    pts = vertices[face]
    k = len(face)
    centre = pts.mean(axis=0)
    items = []
    for j in range(k):
        prev_mid = 0.5 * (pts[j - 1] + pts[j])
        next_mid = 0.5 * (pts[j] + pts[(j + 1) % k])
        items.append((pts[j], prev_mid, next_mid, (pts[j] + prev_mid + next_mid + centre) / 4.0))
    return centre, items


def build_mesh(mode, grid, count, iterations, stage):
    """Собирает данные для отображения: вершины и грани результата, а также прежнюю сетку
    (если последнее уточнение Ду-Сабина выполнено не полностью)."""
    rows, cols, _ = grid.shape
    mesh = {"vertices": None, "faces": [], "old_vertices": None, "old_faces": [], "show_old": False}
    if mode == BEZIER:
        surface = bezier_surface(grid, count)
        mesh["vertices"] = surface.reshape(-1, 3)
        mesh["faces"] = grid_faces(count + 1, count + 1)
    elif iterations == 0:
        mesh["vertices"] = grid.reshape(-1, 3)
        mesh["faces"] = grid_faces(rows, cols)
    else:
        old_v, old_f, pts, parts = doo_sabin_run(grid.reshape(-1, 3), grid_faces(rows, cols),
                                                 iterations, stage)
        mesh["vertices"] = pts
        mesh["faces"] = parts
        mesh["old_vertices"] = old_v
        mesh["old_faces"] = old_f
        mesh["show_old"] = stage < 4
    return mesh


# ---------------------------------------------------------------- проекция
def rotate_points(points, yaw, pitch):
    """Поворот точек вокруг вертикальной оси Z на угол yaw и наклон вокруг оси X на угол pitch."""
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    c, s = np.cos(pitch), np.sin(pitch)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return np.asarray(points, dtype=float) @ (rx @ rz).T


def project_points(points, yaw, pitch, width, height):
    """Перспективная проекция. Возвращает экранные координаты (N, 2), глубину (N,)
    и повёрнутые точки (N, 3)."""
    p = rotate_points(points, yaw, pitch)
    scale = 0.3 * min(width, height)
    k = CAMERA / (CAMERA + p[:, 1])
    sx = width / 2.0 + scale * p[:, 0] * k
    sy = height / 2.0 - scale * p[:, 2] * k
    return np.column_stack([sx, sy]), p[:, 1], p


def face_shade(rotated, face):
    """Яркость грани по углу между её нормалью и направлением света."""
    if len(face) < 3:
        return 0.7
    a, b, c = rotated[face[0]], rotated[face[1]], rotated[face[2]]
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n)
    if length < 1e-12:
        return 0.7
    light = np.array([0.3, -0.6, 0.8])
    light /= np.linalg.norm(light)
    return 0.35 + 0.65 * abs(float(np.dot(n / length, light)))


class SurfaceCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(700, 480)
        self.mode = BEZIER
        self.rows = 4
        self.cols = 4
        self.count = 12          # параметр разбиения поверхности Безье
        self.iterations = 2      # количество уточнений Ду-Сабина
        self.stage = 4           # этап последнего уточнения Ду-Сабина
        self.face_index = 0      # грань, для которой показан расчёт точек
        self.show_control = True
        self.show_refined = True
        self.show_fill = True
        self.yaw = 0.6
        self.pitch = 0.9
        self.grid = make_grid(self.rows, self.cols)
        self.selected = None
        self.drag_mode = None
        self.last_pos = None
        self.mesh = None
        self.on_info = None      # функция вывода текста подсказки
        self.on_faces = None     # функция, получающая число граней сетки перед уточнением
        self.rebuild()

    def set_mode(self, mode):
        self.mode = mode
        self.rebuild()

    def set_size(self, rows, cols):
        self.rows = rows
        self.cols = cols
        self.grid = make_grid(rows, cols)
        self.selected = None
        self.rebuild()

    def set_count(self, value):
        if self.mode == BEZIER:
            self.count = value
        else:
            self.iterations = value
        self.rebuild()

    def set_stage(self, value):
        self.stage = value
        self.rebuild()

    def set_face(self, value):
        self.face_index = value
        self.rebuild()

    def set_flags(self, control, refined, fill):
        self.show_control = control
        self.show_refined = refined
        self.show_fill = fill
        self.update()

    def reset_points(self):
        self.grid = make_grid(self.rows, self.cols)
        self.selected = None
        self.rebuild()

    def rebuild(self):
        """Пересчитывает поверхность и обновляет подсказки."""
        self.mesh = build_mesh(self.mode, self.grid, self.count, self.iterations, self.stage)
        if self.mode == DOO_SABIN and self.iterations > 0 and self.on_faces:
            self.on_faces(len(self.mesh["old_faces"]))
        text = ""
        if self.selected is not None:
            i, j = self.selected
            x, y, z = self.grid[i, j]
            text = f"Выбрана точка P[{i}][{j}] = ({x:.2f}; {y:.2f}; {z:.2f}). "
        if self.on_info:
            self.on_info(text + self.construction_text())
        self.update()

    def construction_text(self):
        """Текст с расчётом точек выбранной грани (этапы 1-3 уточнения Ду-Сабина)."""
        mesh = self.mesh
        if self.mode != DOO_SABIN or not mesh["show_old"]:
            return ""
        f = min(self.face_index, len(mesh["old_faces"]) - 1)
        centre, items = face_construction(mesh["old_vertices"], mesh["old_faces"], f)
        lines = [f"Грань {f}: центр ({centre[0]:.2f}; {centre[1]:.2f}; {centre[2]:.2f})."]
        for n, (_, _, _, q) in enumerate(items):
            lines.append(f"Точка грани {n}: ({q[0]:.2f}; {q[1]:.2f}; {q[2]:.2f}).")
        return " ".join(lines)

    # ---------------------------------------------------------------- мышь
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            w, h = self.width(), self.height()
            screen, _, _ = project_points(self.grid.reshape(-1, 3), self.yaw, self.pitch, w, h)
            click = np.array([event.position().x(), event.position().y()])
            distances = np.linalg.norm(screen - click, axis=1)
            nearest = int(np.argmin(distances))
            # Если щёлкнули рядом с контрольной точкой, выбираем её; иначе вращаем сцену.
            if distances[nearest] < 12:
                self.selected = (nearest // self.cols, nearest % self.cols)
                self.drag_mode = "point"
            else:
                self.selected = None
                self.drag_mode = "rotate"
            self.last_pos = click
            self.rebuild()

    def mouseMoveEvent(self, event):
        if self.drag_mode is None or not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        pos = np.array([event.position().x(), event.position().y()])
        dx, dy = pos - self.last_pos
        self.last_pos = pos
        if self.drag_mode == "point" and self.selected is not None:
            # Перемещение точки по вертикали меняет её высоту z.
            scale = 0.3 * min(self.width(), self.height()) * max(np.cos(self.pitch), 0.3)
            self.grid[self.selected[0], self.selected[1], 2] -= dy / scale
            self.rebuild()
        elif self.drag_mode == "rotate":
            self.yaw += dx * 0.01
            self.pitch = float(np.clip(self.pitch + dy * 0.01, 0.05, 1.5))
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_mode = None

    # ---------------------------------------------------------------- рисование
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#fbfcff"))
        w, h = self.width(), self.height()
        mesh = self.mesh

        def polygon(screen, face):
            return QPolygonF([QPointF(float(screen[k][0]), float(screen[k][1])) for k in face])

        # Прежняя сетка (до выполняемого этапа уточнения) - штриховые линии.
        if mesh["show_old"]:
            old_screen, _, _ = project_points(mesh["old_vertices"], self.yaw, self.pitch, w, h)
            painter.setPen(QPen(QColor("#9aa5b1"), 1, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for face in mesh["old_faces"]:
                painter.drawPolygon(polygon(old_screen, face))

        # Результат: грани рисуются от дальних к ближним.
        screen, depth, rotated = project_points(mesh["vertices"], self.yaw, self.pitch, w, h)
        order = sorted(mesh["faces"], key=lambda fc: -float(np.mean(depth[fc])))
        painter.setPen(QPen(QColor("#1769aa"), 1.5))
        for face in order:
            if self.show_fill:
                shade = face_shade(rotated, face)
                painter.setBrush(QBrush(QColor(int(110 * shade + 30), int(170 * shade + 30),
                                               int(235 * shade + 10), 215)))
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(polygon(screen, face))

        # Вершины уточнённого полигона (точки грани или точки поверхности).
        if self.show_refined or mesh["show_old"]:
            painter.setPen(QPen(QColor("#d62828" if mesh["show_old"] else "#2a9d8f"), 1))
            painter.setBrush(QBrush(QColor("#d62828" if mesh["show_old"] else "#2a9d8f")))
            radius = 3 if len(screen) < 150 else (2 if len(screen) < 600 else 1)
            for p in screen:
                painter.drawEllipse(QPointF(float(p[0]), float(p[1])), radius, radius)

        # Расчёт точек выбранной грани: вершина, середины двух рёбер и центр грани.
        if self.mode == DOO_SABIN and mesh["show_old"]:
            f = min(self.face_index, len(mesh["old_faces"]) - 1)
            centre, items = face_construction(mesh["old_vertices"], mesh["old_faces"], f)
            pts = [centre]
            for v, m1, m2, q in items:
                pts.extend([v, m1, m2, q])
            construction, _, _ = project_points(np.array(pts), self.yaw, self.pitch, w, h)
            painter.setPen(QPen(QColor("#e09f3e"), 2))
            for n in range(len(items)):
                c0 = construction[0]
                v, m1, m2, q = construction[1 + 4 * n: 5 + 4 * n]
                for a, b in ((v, m1), (v, m2), (v, c0)):
                    painter.drawLine(QPointF(float(a[0]), float(a[1])), QPointF(float(b[0]), float(b[1])))
            painter.setBrush(QBrush(QColor("#e09f3e")))
            for n in range(len(items)):
                for p in construction[2 + 4 * n: 4 + 4 * n]:
                    painter.drawEllipse(QPointF(float(p[0]), float(p[1])), 4, 4)
            painter.drawEllipse(QPointF(float(construction[0][0]), float(construction[0][1])), 5, 5)

        # Исходный контрольный полигон: сетка и точки.
        if self.show_control:
            gscreen, _, _ = project_points(self.grid.reshape(-1, 3), self.yaw, self.pitch, w, h)
            painter.setPen(QPen(QColor("#9aa5b1"), 2, Qt.PenStyle.DashLine))
            for i in range(self.rows):
                for j in range(self.cols):
                    a = gscreen[i * self.cols + j]
                    if j + 1 < self.cols:
                        b = gscreen[i * self.cols + j + 1]
                        painter.drawLine(QPointF(float(a[0]), float(a[1])), QPointF(float(b[0]), float(b[1])))
                    if i + 1 < self.rows:
                        b = gscreen[(i + 1) * self.cols + j]
                        painter.drawLine(QPointF(float(a[0]), float(a[1])), QPointF(float(b[0]), float(b[1])))
            painter.setPen(QPen(QColor("#7f5539"), 1))
            for i in range(self.rows):
                for j in range(self.cols):
                    p = gscreen[i * self.cols + j]
                    chosen = self.selected == (i, j)
                    painter.setBrush(QBrush(QColor("#d62828" if chosen else "#f4a261")))
                    painter.drawEllipse(QPointF(float(p[0]), float(p[1])), 7 if chosen else 6,
                                        7 if chosen else 6)

        painter.setPen(QPen(QColor("#243447"), 1))
        painter.setFont(QFont("Arial", 9))
        painter.drawText(12, 20, "Контрольные точки — оранжевые; поверхность — синяя")
        if self.mode == BEZIER:
            painter.drawText(12, 38, f"Размер массива: {self.rows} x {self.cols}; разбиений: {self.count}")
        else:
            painter.drawText(12, 38, f"Размер массива: {self.rows} x {self.cols}; "
                                     f"уточнений Ду-Сабина: {self.iterations}; этап: {self.stage}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Лабораторная работа №12 — построение поверхностей")
        self.resize(980, 700)
        root = QWidget()
        layout = QVBoxLayout(root)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Алгоритм:"))
        self.mode = QComboBox()
        self.mode.addItems(["Поверхность Безье", "Поверхность Ду-Сабина"])
        controls.addWidget(self.mode)

        controls.addWidget(QLabel("Строк:"))
        self.rows_spin = QSpinBox()
        self.rows_spin.setRange(2, 8)
        self.rows_spin.setValue(4)
        controls.addWidget(self.rows_spin)

        controls.addWidget(QLabel("Столбцов:"))
        self.cols_spin = QSpinBox()
        self.cols_spin.setRange(2, 8)
        self.cols_spin.setValue(4)
        controls.addWidget(self.cols_spin)

        controls.addWidget(QLabel("Разбиений:"))
        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 50)
        self.count_spin.setValue(12)
        controls.addWidget(self.count_spin)

        controls.addWidget(QLabel("Этап:"))
        self.stage_spin = QSpinBox()
        self.stage_spin.setRange(1, 4)
        self.stage_spin.setValue(4)
        controls.addWidget(self.stage_spin)

        controls.addWidget(QLabel("Грань №:"))
        self.face_spin = QSpinBox()
        self.face_spin.setRange(0, 8)
        controls.addWidget(self.face_spin)
        layout.addLayout(controls)

        options = QHBoxLayout()
        self.control_box = QCheckBox("Исходный контрольный полигон")
        self.control_box.setChecked(True)
        options.addWidget(self.control_box)
        self.refined_box = QCheckBox("Вершины уточнённого полигона")
        self.refined_box.setChecked(True)
        options.addWidget(self.refined_box)
        self.fill_box = QCheckBox("Закраска граней")
        self.fill_box.setChecked(True)
        options.addWidget(self.fill_box)
        self.reset_btn = QPushButton("Сбросить точки")
        options.addWidget(self.reset_btn)
        layout.addLayout(options)

        self.canvas = SurfaceCanvas()
        layout.addWidget(self.canvas, 1)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

        note = QLabel("Перетаскивайте пустое место мышью, чтобы вращать поверхность. Щёлкните по контрольной "
                      "точке и перетащите её вверх или вниз, чтобы изменить высоту. Для поверхности Ду-Сабина "
                      "этапы 1–4: точки граней, грани F, грани E, грани V. Кнопка «Сбросить точки» "
                      "возвращает пример.")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.canvas.on_info = self.info.setText
        self.canvas.on_faces = self.on_faces
        self.mode.currentIndexChanged.connect(self.on_mode)
        self.rows_spin.valueChanged.connect(self.on_size)
        self.cols_spin.valueChanged.connect(self.on_size)
        self.count_spin.valueChanged.connect(self.canvas.set_count)
        self.stage_spin.valueChanged.connect(self.canvas.set_stage)
        self.face_spin.valueChanged.connect(self.canvas.set_face)
        self.control_box.stateChanged.connect(self.on_flags)
        self.refined_box.stateChanged.connect(self.on_flags)
        self.fill_box.stateChanged.connect(self.on_flags)
        self.reset_btn.clicked.connect(self.canvas.reset_points)
        self.on_mode(0)
        self.setCentralWidget(root)

    def on_mode(self, index):
        # Параметр разбиения: для поверхности Безье - число шагов по u и v,
        # для поверхности Ду-Сабина - число уточнений.
        self.count_spin.blockSignals(True)
        if index == BEZIER:
            self.count_spin.setRange(1, 50)
            self.count_spin.setValue(self.canvas.count)
        else:
            self.count_spin.setRange(0, 4)
            self.count_spin.setValue(self.canvas.iterations)
        self.count_spin.blockSignals(False)
        self.stage_spin.setEnabled(index == DOO_SABIN)
        self.face_spin.setEnabled(index == DOO_SABIN)
        self.canvas.set_mode(index)

    def on_size(self):
        self.canvas.set_size(self.rows_spin.value(), self.cols_spin.value())

    def on_faces(self, count):
        self.face_spin.blockSignals(True)
        self.face_spin.setMaximum(max(count - 1, 0))
        self.face_spin.blockSignals(False)

    def on_flags(self):
        self.canvas.set_flags(self.control_box.isChecked(), self.refined_box.isChecked(),
                              self.fill_box.isChecked())


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
