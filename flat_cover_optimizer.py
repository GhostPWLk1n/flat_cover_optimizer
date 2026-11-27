# SPDX-License-Identifier: GPL-3.0-or-later
# Flat Cover Optimizer — перестроение плоских покрытий (дороги, поля, участки)
# в регулярную сетку с сохранением точного контура и высот.

bl_info = {
    "name": "Flat Cover Optimizer (оптимизация покрытий)",
    "author": "Павел Фомин",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),
    "location": "3D Viewport > Sidebar (N) > Покрытия",
    "description": "Перестраивает плохо триангулированные плоские покрытия в регулярную сетку "
                   "с точным контуром, отверстиями и высотами исходной поверхности",
    "category": "Mesh",
}

import math

import bpy
import bmesh
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty
from mathutils import Vector
from mathutils.geometry import box_fit_2d

SUPPORTED_TYPES = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}


# ---------------------------------------------------------------------------
#  Геометрия
# ---------------------------------------------------------------------------

def grid_axes(angle):
    """Две горизонтальные оси сетки, повёрнутые на angle вокруг Z."""
    c, s = math.cos(angle), math.sin(angle)
    return Vector((c, s, 0.0)), Vector((-s, c, 0.0))


def auto_grid_angle(bm):
    """Угол сетки по минимальному описанному прямоугольнику контура (в плане)."""
    pts = [v.co.xy for v in bm.verts if v.is_boundary] or [v.co.xy for v in bm.verts]
    if len(pts) < 3:
        return 0.0
    a = box_fit_2d(pts)
    best_area, best_ang = None, 0.0
    for cand in (a, -a):  # знак угла в box_fit_2d проверяем площадью
        au, av = grid_axes(cand)
        us = [p.x * au.x + p.y * au.y for p in pts]
        vs = [p.x * av.x + p.y * av.y for p in pts]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        if best_area is None or area < best_area:
            best_area, best_ang = area, cand
    q = math.pi / 2  # квадратная сетка симметрична на 90°
    best_ang = math.fmod(best_ang, q)
    if best_ang > q / 2:
        best_ang -= q
    elif best_ang < -q / 2:
        best_ang += q
    return best_ang


def grid_lines(bm, axis, origin, step, eps):
    ds = [v.co.dot(axis) for v in bm.verts]
    lo, hi = min(ds), max(ds)
    k0 = math.ceil((lo - origin) / step)
    k1 = math.floor((hi - origin) / step)
    return [origin + k * step for k in range(k0, k1 + 1)
            if lo + eps < origin + k * step < hi - eps]


def cut_by_lines(bm, axis, lines, eps):
    """Режет сетку вертикальными плоскостями. Рекурсивно делит область пополам,
    чтобы каждый разрез получал только грани своей полосы: O(N·log L) вместо O(N·L)."""

    def rec(faces, lo, hi):
        if lo >= hi or not faces:
            return
        mid = (lo + hi) // 2
        d = lines[mid]
        verts, edges = set(), set()
        for f in faces:
            verts.update(f.verts)
            edges.update(f.edges)
        res = bmesh.ops.bisect_plane(
            bm, geom=list(verts) + list(edges) + list(faces),
            dist=eps, plane_co=axis * d, plane_no=axis)
        region = set(faces)
        for el in res["geom_cut"]:
            if isinstance(el, bmesh.types.BMEdge):
                region.update(el.link_faces)
        left, right = [], []
        for f in region:
            if f.is_valid:
                (left if f.calc_center_median().dot(axis) < d else right).append(f)
        rec(left, lo, mid)
        rec(right, mid + 1, hi)

    if lines:
        rec(list(bm.faces), 0, len(lines))


def on_line(val, origin, step, eps):
    t = (val - origin) / step
    return abs(t - round(t)) * step <= eps


def is_grid_edge(e, au, av, ou, ov, step, eps):
    a, b = e.verts[0].co, e.verts[1].co
    ua, ub = a.dot(au), b.dot(au)
    if abs(ua - ub) <= eps and on_line(ua, ou, step, eps):
        return True
    va, vb = a.dot(av), b.dot(av)
    return abs(va - vb) <= eps and on_line(va, ov, step, eps)


def is_feature(e, P):
    """Рёбра, которые нельзя растворять: контур, смена материала, острые, изломы."""
    if len(e.link_faces) != 2:
        return True
    f1, f2 = e.link_faces
    if P.keep_materials and f1.material_index != f2.material_index:
        return True
    if P.keep_sharp and not e.smooth:
        return True
    if P.feature_angle < math.pi - 1e-6 and e.calc_face_angle(0.0) > P.feature_angle:
        return True
    return False


def dissolve_inner(bm, keep_fn):
    edges = [e for e in bm.edges if len(e.link_faces) == 2 and not keep_fn(e)]
    if edges:
        bmesh.ops.dissolve_edges(bm, edges=edges, use_verts=False, use_face_split=False)
    wires = [e for e in bm.edges if not e.link_faces]
    if wires:
        bmesh.ops.delete(bm, geom=wires, context='EDGES')
    loose = [v for v in bm.verts if not v.link_edges]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='VERTS')


def merge_slivers(bm, min_area, can_cross):
    """Склеивает узкие обрезки ячеек (линия сетки прошла у самого контура) с соседом."""
    for _ in range(4):
        targets = set()
        for f in bm.faces:
            if f.calc_area() >= min_area:
                continue
            best, best_len = None, -1.0
            for e in f.edges:
                if len(e.link_faces) != 2 or e in targets or not can_cross(e):
                    continue
                L = e.calc_length()
                if L > best_len:
                    best, best_len = e, L
            if best is not None:
                targets.add(best)
        if not targets:
            break
        bmesh.ops.dissolve_edges(bm, edges=list(targets), use_verts=False)


def dist_point_segment(p, a, b):
    ab = b - a
    L2 = ab.length_squared
    if L2 < 1e-24:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / L2))
    return (a + ab * t - p).length


def dp_keep(pts, tol):
    """Дуглас–Пекер: какие точки цепочки оставить."""
    n = len(pts)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = pts[i], pts[j]
        best_d, best_k = -1.0, -1
        for k in range(i + 1, j):
            d = dist_point_segment(pts[k], a, b)
            if d > best_d:
                best_d, best_k = d, k
        if best_d > tol:
            keep[best_k] = True
            stack.append((i, best_k))
            stack.append((best_k, j))
    return keep


def simplify_chains(bm, is_free, edge_ok, tol):
    """Упрощает цепочки вершин степени 2 (контур или линии сетки) с допуском tol (3D)."""
    visited = set()
    remove = []

    def walk(v0, e0):
        chain, v, e = [v0], v0, e0
        while True:
            visited.add(e)
            v = e.other_vert(v)
            chain.append(v)
            if v == v0 or not is_free(v):
                break
            e_next = None
            for e2 in v.link_edges:
                if e2 != e:
                    e_next = e2
            if e_next is None or e_next in visited:
                break
            e = e_next
        return chain

    def process(chain):
        pts = [v.co.copy() for v in chain]
        if chain[0] == chain[-1]:  # замкнутая цепочка: делим по самой дальней точке
            n = len(chain) - 1
            if n < 4:
                return
            m = max(range(1, n), key=lambda k: (pts[k] - pts[0]).length)
            for lo, hi in ((0, m), (m, n)):
                seg = pts[lo:hi + 1]
                if len(seg) < 3:
                    continue
                keep = dp_keep(seg, tol)
                if not any(keep[1:-1]):
                    k = max(range(1, len(seg) - 1),
                            key=lambda t: dist_point_segment(seg[t], seg[0], seg[-1]))
                    keep[k] = True
                remove.extend(chain[lo + t] for t in range(1, len(seg) - 1) if not keep[t])
        elif len(chain) >= 3:
            keep = dp_keep(pts, tol)
            remove.extend(chain[t] for t in range(1, len(chain) - 1) if not keep[t])

    for v in list(bm.verts):
        if is_free(v):
            continue
        for e in v.link_edges:
            if edge_ok(e) and e not in visited:
                process(walk(v, e))
    for e in list(bm.edges):  # замкнутые петли без опорных вершин
        if e not in visited and edge_ok(e) and is_free(e.verts[0]):
            process(walk(e.verts[0], e))

    # защита: у грани должно остаться не меньше 3 вершин
    remove_set = set(remove)
    for f in {f for v in remove_set for f in v.link_faces}:
        left = [v for v in f.verts if v not in remove_set]
        for v in f.verts:
            if len(left) >= 3:
                break
            if v in remove_set:
                remove_set.discard(v)
                left.append(v)
    if remove_set:
        bmesh.ops.dissolve_verts(bm, verts=list(remove_set))
    return len(remove_set)


# ---------------------------------------------------------------------------
#  Обработка объекта
# ---------------------------------------------------------------------------

def build_bmesh(context, obj):
    depsgraph = context.evaluated_depsgraph_get()
    ob_eval = obj.evaluated_get(depsgraph)
    me = ob_eval.to_mesh()
    bm = bmesh.new()
    if me is not None:
        bm.from_mesh(me)
    ob_eval.to_mesh_clear()
    return bm


def optimize_bmesh(bm, P):
    """Основной алгоритм. bm — в мировых координатах. Возвращает (au, av)."""
    # 1. Чистка: слить дубли (импорт DWG/DXF часто даёт несшитые треугольники)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=P.merge_dist)
    bmesh.ops.dissolve_degenerate(bm, dist=P.merge_dist, edges=bm.edges[:])

    # 2. Покрытие «смотрит вверх»: разворачиваем грани по Z — согласованная ориентация
    bm.normal_update()
    for f in bm.faces:
        if f.normal.z < 0.0:
            f.normal_flip()
    bm.normal_update()

    step = P.cell_size
    max_abs = max(max(abs(c) for c in v.co) for v in bm.verts)
    eps = max(step * 1e-4, max_abs * 4e-7, 1e-6)  # учитываем точность float32

    # 3. Ориентация сетки
    if P.angle_mode == 'WORLD':
        ang = 0.0
    elif P.angle_mode == 'AUTO':
        ang = auto_grid_angle(bm)
    else:
        ang = P.angle
    au, av = grid_axes(ang)
    off = Vector((P.offset[0], P.offset[1], 0.0))
    ou, ov = off.dot(au), off.dot(av)

    # 4. Нарезка вертикальными плоскостями: Z новых точек берётся с исходной поверхности
    cut_by_lines(bm, au, grid_lines(bm, au, ou, step, eps), eps)
    cut_by_lines(bm, av, grid_lines(bm, av, ov, step, eps), eps)
    bm.normal_update()

    # 5. Растворяем всё, что не сетка и не значимое ребро
    def feature(e):
        return is_feature(e, P)

    dissolve_inner(bm, lambda e: feature(e) or is_grid_edge(e, au, av, ou, ov, step, eps))

    # 6. Обрезки у контура
    if P.min_cell > 0.0:
        merge_slivers(bm, P.min_cell * step * step, lambda e: not feature(e))

    # 7. Лишние вершины на линиях сетки (с учётом рельефа)
    xy_eps = eps * 4

    def interior_free(v):
        if v.is_boundary or len(v.link_edges) != 2:
            return False
        e1, e2 = v.link_edges
        if e1.is_boundary or e2.is_boundary:
            return False
        a, b = e1.other_vert(v).co, e2.other_vert(v).co
        return dist_point_segment(v.co.xy, a.xy, b.xy) <= xy_eps

    simplify_chains(bm, interior_free, lambda e: not e.is_boundary, max(P.z_tol, eps))

    # 8. Упрощение контура (плотные дуги из DWG)
    if P.boundary_tol > 0.0:
        def boundary_free(v):
            return (len(v.link_edges) == 2 and len(v.link_faces) == 1
                    and all(e.is_boundary for e in v.link_edges))
        simplify_chains(bm, boundary_free, lambda e: e.is_boundary, P.boundary_tol)

    # 9. Тип граней
    if P.face_mode != 'NGON':
        faces = [f for f in bm.faces if len(f.verts) > 3 and
                 (P.face_mode == 'TRI_ALL' or len(f.verts) != 4)]
        if faces:
            bmesh.ops.triangulate(bm, faces=faces, quad_method='BEAUTY', ngon_method='BEAUTY')

    # 10. UV в плане по осям сетки
    if P.uv_mode == 'PLANAR' and bm.verts:
        uvl = bm.loops.layers.uv.verify()
        s = 1.0 / P.uv_scale
        u0 = math.floor(min(v.co.dot(au) for v in bm.verts) * s)
        v0 = math.floor(min(v.co.dot(av) for v in bm.verts) * s)
        for f in bm.faces:
            for loop in f.loops:
                co = loop.vert.co
                loop[uvl].uv = (co.dot(au) * s - u0, co.dot(av) * s - v0)

    bm.normal_update()


def process_object(context, obj, P):
    bm = build_bmesh(context, obj)
    if not bm.faces:
        bm.free()
        return None, "нет граней"
    mw = obj.matrix_world.copy()
    try:
        mw_inv = mw.inverted()
    except ValueError:
        bm.free()
        return None, "вырожденная матрица трансформации"

    bm.transform(mw)
    stats = [len(bm.faces), len(bm.verts)]
    optimize_bmesh(bm, P)
    stats += [len(bm.faces), len(bm.verts)]
    bm.transform(mw_inv)

    name = obj.name + "_opt"
    me_new = bpy.data.meshes.new(name)
    bm.to_mesh(me_new)
    bm.free()
    for slot in obj.material_slots:
        me_new.materials.append(slot.material)

    new_obj = bpy.data.objects.new(name, me_new)
    cols = obj.users_collection or (context.collection,)
    for col in cols:
        col.objects.link(new_obj)
    new_obj.matrix_world = mw
    return new_obj, stats


# ---------------------------------------------------------------------------
#  Оператор и панель
# ---------------------------------------------------------------------------

class MESH_OT_flat_cover_optimize(bpy.types.Operator):
    bl_idname = "mesh.flat_cover_optimize"
    bl_label = "Оптимизировать покрытие"
    bl_description = ("Перестроить выбранные покрытия в регулярную сетку "
                      "с сохранением контура, отверстий и высот")
    bl_options = {'REGISTER', 'UNDO'}

    cell_size: FloatProperty(
        name="Размер ячейки", default=2.0, min=1e-4, soft_min=0.1, soft_max=50.0,
        subtype='DISTANCE', unit='LENGTH')
    angle_mode: EnumProperty(
        name="Ориентация", default='AUTO',
        items=[('AUTO', "Авто", "По минимальному описанному прямоугольнику каждого объекта"),
               ('WORLD', "По осям мира", "Общая сетка для всех объектов (стыкуются ячейки)"),
               ('CUSTOM', "Задать угол", "Ручной угол поворота сетки")])
    angle: FloatProperty(name="Угол", default=0.0, min=-math.pi, max=math.pi, subtype='ANGLE')
    offset: FloatVectorProperty(name="Смещение сетки", size=2, default=(0.0, 0.0),
                                subtype='TRANSLATION', unit='LENGTH')
    merge_dist: FloatProperty(
        name="Слияние вершин", default=0.001, min=0.0, soft_max=0.1,
        subtype='DISTANCE', unit='LENGTH',
        description="Сшить совпадающие вершины перед обработкой")
    feature_angle: FloatProperty(
        name="Угол излома", default=math.radians(60.0), min=0.0, max=math.pi, subtype='ANGLE',
        description="Рёбра с изломом больше этого угла сохраняются (бордюры, откосы)")
    keep_materials: BoolProperty(name="Границы материалов", default=True,
                                 description="Не объединять грани с разными материалами")
    keep_sharp: BoolProperty(name="Острые рёбра (Mark Sharp)", default=False)
    min_cell: FloatProperty(
        name="Мин. обрезок", default=0.15, min=0.0, max=0.9, subtype='FACTOR',
        description="Обрезки ячеек меньше этой доли площади ячейки сливаются с соседом")
    z_tol: FloatProperty(
        name="Допуск по высоте", default=0.02, min=0.0, soft_max=1.0,
        subtype='DISTANCE', unit='LENGTH',
        description="Вершины на линиях сетки удаляются, если рельеф отклоняется меньше допуска")
    boundary_tol: FloatProperty(
        name="Упрощение контура", default=0.005, min=0.0, soft_max=0.5,
        subtype='DISTANCE', unit='LENGTH',
        description="Допуск упрощения контура (0 — контур без изменений)")
    face_mode: EnumProperty(
        name="Грани", default='NGON',
        items=[('NGON', "N-угольники", "Квадраты внутри, многоугольники у контура"),
               ('TRI_BORDER', "Триангулировать край", "Квадраты внутри, треугольники у контура"),
               ('TRI_ALL', "Всё в треугольники", "")])
    uv_mode: EnumProperty(
        name="UV", default='KEEP',
        items=[('KEEP', "Сохранить", "Интерполировать исходную развёртку"),
               ('PLANAR', "В плане", "Планарная развёртка по осям сетки")])
    uv_scale: FloatProperty(name="Размер тайла UV", default=1.0, min=1e-4,
                            subtype='DISTANCE', unit='LENGTH')
    hide_original: BoolProperty(name="Скрыть исходные", default=True)

    @classmethod
    def poll(cls, context):
        return any(o.type in SUPPORTED_TYPES for o in context.selected_objects)

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.use_property_decorate = False
        col = lay.column(heading="Сетка")
        col.prop(self, "cell_size")
        col.prop(self, "angle_mode")
        if self.angle_mode == 'CUSTOM':
            col.prop(self, "angle")
        col.prop(self, "offset")
        col = lay.column(heading="Сохранять")
        col.prop(self, "feature_angle")
        col.prop(self, "keep_materials")
        col.prop(self, "keep_sharp")
        col = lay.column(heading="Чистка")
        col.prop(self, "merge_dist")
        col.prop(self, "min_cell")
        col.prop(self, "z_tol")
        col.prop(self, "boundary_tol")
        col = lay.column(heading="Результат")
        col.prop(self, "face_mode")
        col.prop(self, "uv_mode")
        if self.uv_mode == 'PLANAR':
            col.prop(self, "uv_scale")
        col.prop(self, "hide_original")

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        objs = [o for o in context.selected_objects if o.type in SUPPORTED_TYPES]
        created, done, problems = [], [], []
        tot = [0, 0, 0, 0]
        for obj in objs:
            try:
                new_obj, st = process_object(context, obj, self)
            except Exception as ex:  # не роняем весь пакет из-за одного объекта
                problems.append(f"{obj.name}: {ex}")
                continue
            if new_obj is None:
                problems.append(f"{obj.name}: {st}")
                continue
            created.append(new_obj)
            done.append(obj)
            tot = [a + b for a, b in zip(tot, st)]

        for o in objs:
            o.select_set(False)
        if self.hide_original:
            for o in done:
                o.hide_set(True)
        for o in created:
            o.select_set(True)
        if created:
            context.view_layer.objects.active = created[0]

        for p in problems:
            self.report({'WARNING'}, p)
        if not created:
            return {'CANCELLED'}
        self.report({'INFO'}, f"Объектов: {len(created)}; граней {tot[0]} → {tot[2]}, "
                              f"вершин {tot[1]} → {tot[3]}")
        return {'FINISHED'}


class VIEW3D_PT_flat_cover(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Покрытия"
    bl_label = "Оптимизация покрытий"

    def draw(self, context):
        col = self.layout.column()
        n = sum(1 for o in context.selected_objects if o.type in SUPPORTED_TYPES)
        col.label(text=f"Выбрано покрытий: {n}")
        col.operator(MESH_OT_flat_cover_optimize.bl_idname, icon='MESH_GRID')
        col.separator()
        col.label(text="Параметры — в панели F9", icon='INFO')


def menu_func(self, context):
    self.layout.operator(MESH_OT_flat_cover_optimize.bl_idname, icon='MESH_GRID')


classes = (MESH_OT_flat_cover_optimize, VIEW3D_PT_flat_cover)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.VIEW3D_MT_object.append(menu_func)


def unregister():
    bpy.types.VIEW3D_MT_object.remove(menu_func)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
