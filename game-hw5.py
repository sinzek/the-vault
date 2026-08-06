#!/usr/bin/env python3
"""
COSC 4370 Homework #5 - "The Vault"
by Chase Brock
"""

import itertools
import json
import math
import os
import random
import sys
from collections import deque

import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, "hw5_best_times.json")
PHI = (1 + math.sqrt(5)) / 2
EPS = 1e-6

TEXTURE_FILES = ("wall.png", "floor.png", "ceiling.png",
                 "exit.png", "glow.png", "path_hint.png")

CELL = 4.0
WALL_T = 0.30
WALL_H = 3.20
CEIL_H = 3.35
EYE = 1.62
PLAYER_R = 0.42

WALK = 6.2
SPRINT = 1.35
HASTE = 1.70
MIRED = 0.42

MOUSE_SENS = 0.11
PITCH_LIMIT = 88.0
FOV = 72.0

FOG_NORMAL = 0.088
FOG_BLACKOUT = 0.46
FOG_SURVEY = 0.004
FOG_COLOR = (0.014, 0.014, 0.024, 1.0)

FLARE_FALLOFF = (0.60, 0.16, 0.09)
FLARE_GAIN = 1.35
ARTEFACT_FALLOFF = (1.00, 0.26, 0.34)
ARTEFACT_GAIN = 0.50

GRID_MIN, GRID_MAX, GRID_DEFAULT = 8, 20, 12

HASTE_TIME = 6.0
MIRED_TIME = 5.0
MIRROR_TIME = 8.0
BLACKOUT_TIME = 6.0
CHRONO_TIME = 8.0
SPIN_TIME = 0.28
ARROW_TIME = 5.0
MAP_TIME = 20.0
TRAP_COOLDOWN = 2.5
SURVEY_RISE, SURVEY_HOLD = 0.55, 4.0
BANNER_TIME = 2.2

UNKNOWN_COLOUR = (0.86, 0.84, 0.78)

SPIKE_UP = 1.15
SPIKE_WARN = 0.45
SPIKE_SLAM = 0.10
SPIKE_DOWN = 0.75
SPIKE_RISE = 0.55
SPIKE_CYCLE = SPIKE_UP + SPIKE_WARN + SPIKE_SLAM + SPIKE_DOWN + SPIKE_RISE
SPIKE_LEN = 1.05
SPIKE_REST = 0.04
SPIKE_CRUSH_Y = 1.30
SPIKE_INSET = 0.12
SPIKE_GRID = 5

NORTH, EAST, SOUTH, WEST = 1, 2, 4, 8
STEP = {NORTH: (0, -1), EAST: (1, 0), SOUTH: (0, 1), WEST: (-1, 0)}
FLIP = {NORTH: SOUTH, SOUTH: NORTH, EAST: WEST, WEST: EAST}


def tetrahedron():
    return [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def cube():
    return [(x, y, z) for x in (1, -1) for y in (1, -1) for z in (1, -1)]


def octahedron():
    return [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def dodecahedron():
    verts = [(x, y, z) for x in (1, -1) for y in (1, -1) for z in (1, -1)]
    for s in (1, -1):
        for t in (1, -1):
            verts += [(0, s / PHI, t * PHI),
                      (s / PHI, t * PHI, 0),
                      (s * PHI, 0, t / PHI)]
    return verts


def icosahedron():
    verts = []
    for s in (1, -1):
        for t in (1, -1):
            verts += [(0, s * 1, t * PHI), (s * 1, t * PHI, 0), (s * PHI, 0, t * 1)]
    return verts


def build_faces(V):
    n = len(V)
    planes = []
    for i, j, k in itertools.combinations(range(n), 3):
        nrm = np.cross(V[j] - V[i], V[k] - V[i])
        length = np.linalg.norm(nrm)
        if length < EPS:
            continue
        nrm = nrm / length
        off = float(nrm @ V[i])
        if off < 0:
            nrm, off = -nrm, -off
        if off < EPS:
            continue
        if np.max(V @ nrm) > off + EPS:
            continue
        if any(abs(off - o) < EPS and np.allclose(nrm, m, atol=EPS) for m, o in planes):
            continue
        planes.append((nrm, off))

    faces = []
    for nrm, off in planes:
        members = [i for i in range(n) if abs(V[i] @ nrm - off) < EPS]
        centre = V[members].mean(axis=0)
        e1 = V[members[0]] - centre
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(nrm, e1)
        members.sort(key=lambda i: math.atan2((V[i] - centre) @ e2,
                                              (V[i] - centre) @ e1))
        faces.append((tuple(members), nrm))
    return faces


def solid_list(vertices, radius):
    V = np.asarray(vertices, dtype=float)
    V = V * (radius / np.linalg.norm(V[0]))
    faces = build_faces(V)

    lst = glGenLists(1)
    glNewList(lst, GL_COMPILE)
    glBegin(GL_TRIANGLES)
    for face, nrm in faces:
        glNormal3fv(nrm)
        for k in range(1, len(face) - 1):
            for idx in (0, k, k + 1):
                glVertex3fv(V[face[idx]])
    glEnd()
    glEndList()
    return lst


class Maze:
    def __init__(self, n, rng):
        self.n = n
        self.rng = rng
        self.walls = [[NORTH | EAST | SOUTH | WEST for _ in range(n)]
                      for _ in range(n)]
        self.start = (0, 0)
        self.exit = (n - 1, n - 1)
        self._carve()
        self.path = self._solve()
        self.path_set = set(self.path)
        self.branch_depth = self._branch_depth()
        self.dead_ends = [c for c in self.cells()
                          if self.degree(c) == 1 and c not in (self.start, self.exit)]

    def cells(self):
        return [(x, y) for y in range(self.n) for x in range(self.n)]

    def inside(self, cell):
        x, y = cell
        return 0 <= x < self.n and 0 <= y < self.n

    def open(self, cell, d):
        x, y = cell
        return not (self.walls[y][x] & d)

    def exits(self, cell):
        return [d for d in (NORTH, EAST, SOUTH, WEST) if self.open(cell, d)]

    def degree(self, cell):
        return len(self.exits(cell))

    def neighbours(self, cell):
        out = []
        for d in self.exits(cell):
            dx, dy = STEP[d]
            out.append((cell[0] + dx, cell[1] + dy))
        return out

    def _carve(self):
        stack = [self.start]
        seen = {self.start}
        while stack:
            x, y = stack[-1]
            options = []
            for d, (dx, dy) in STEP.items():
                nb = (x + dx, y + dy)
                if self.inside(nb) and nb not in seen:
                    options.append((d, nb))
            if not options:
                stack.pop()
                continue
            d, nb = self.rng.choice(options)
            self.walls[y][x] &= ~d
            self.walls[nb[1]][nb[0]] &= ~FLIP[d]
            seen.add(nb)
            stack.append(nb)

    def _solve(self):
        return self.route(self.start)

    def route(self, origin):
        prev = {origin: None}
        queue = deque([origin])
        while queue:
            cell = queue.popleft()
            if cell == self.exit:
                break
            for nb in self.neighbours(cell):
                if nb not in prev:
                    prev[nb] = cell
                    queue.append(nb)
        if self.exit not in prev:
            return [origin]
        path, cell = [], self.exit
        while cell is not None:
            path.append(cell)
            cell = prev[cell]
        path.reverse()
        return path

    def _branch_depth(self):
        depth = {c: 0 for c in self.path_set}
        queue = deque(self.path_set)
        while queue:
            cell = queue.popleft()
            for nb in self.neighbours(cell):
                if nb not in depth:
                    depth[nb] = depth[cell] + 1
                    queue.append(nb)
        return depth

    def branch_from(self, root):
        out, queue = {root}, deque([root])
        while queue:
            cell = queue.popleft()
            for nb in self.neighbours(cell):
                if nb not in out and nb not in self.path_set:
                    out.add(nb)
                    queue.append(nb)
        return out

    def centre(self, cell):
        return ((cell[0] + 0.5) * CELL, (cell[1] + 0.5) * CELL)

    def cell_at(self, x, z):
        return (int(math.floor(x / CELL)), int(math.floor(z / CELL)))

    def wall_boxes(self):
        boxes = []
        h = WALL_T / 2.0
        for y in range(self.n):
            for x in range(self.n):
                x0, z0 = x * CELL, y * CELL
                x1, z1 = x0 + CELL, z0 + CELL
                if not self.open((x, y), NORTH):
                    boxes.append((x0 - h, z0 - h, x1 + h, z0 + h))
                if not self.open((x, y), WEST):
                    boxes.append((x0 - h, z0 - h, x0 + h, z1 + h))
                if y == self.n - 1 and not self.open((x, y), SOUTH):
                    boxes.append((x0 - h, z1 - h, x1 + h, z1 + h))
                if x == self.n - 1 and not self.open((x, y), EAST):
                    boxes.append((x1 - h, z0 - h, x1 + h, z1 + h))
        return boxes


KINDS = {
    "haste":   dict(solid="tetra",  colour=(0.25, 1.00, 0.45), good=True,
                    domain="MOTION", banner="HASTE",
                    note="the floor pushes you along"),
    "mire":    dict(solid="tetra",  colour=(0.52, 0.36, 0.16), good=False,
                    domain="MOTION", banner="MIRED",
                    note="the floor drinks your speed"),
    "chrono":  dict(solid="cube",   colour=(0.35, 0.78, 1.00), good=True,
                    domain="PASSAGE", banner="CHRONOSTASIS",
                    note="the clock forgets you"),
    "banish":  dict(solid="cube",   colour=(1.00, 0.15, 0.15), good=False,
                    domain="PASSAGE", banner="BANISHED",
                    note="back to the entrance - the clock runs on"),
    "compass": dict(solid="octa",   colour=(1.00, 0.85, 0.25), good=True,
                    domain="BEARING", banner="ARROW +1",
                    note="a charge that points the way"),
    "void":    dict(solid="octa",   colour=(0.55, 0.14, 0.85), good=False,
                    domain="BEARING", banner="LOST IN THE DARK",
                    note="your lamp dies and the vault turns you"),
    "flare":   dict(solid="dodeca", colour=(1.00, 0.55, 0.15), good=True,
                    domain="LIGHT", banner="FLARE +1",
                    note="a light you can leave behind"),
    "mirror":  dict(solid="dodeca", colour=(0.20, 0.95, 0.95), good=False,
                    domain="LIGHT", banner="MIRRORED",
                    note="left is right"),
    "survey":  dict(solid="icosa",  colour=(0.70, 0.92, 1.00), good=True,
                    domain="MEMORY", banner="SURVEY +1",
                    note="a look from above"),
    "amnesia": dict(solid="icosa",  colour=(0.62, 0.10, 0.32), good=False,
                    domain="MEMORY", banner="AMNESIA",
                    note="everything you had mapped is gone"),
}


class SpikeTrap:
    def __init__(self, cell, phase):
        self.cell = cell
        self.phase = phase
        self.blocking = False
        self.was_blocking = False

    def plate_at(self, clock):
        u = (clock + self.phase) % SPIKE_CYCLE
        top = CEIL_H
        low = SPIKE_REST + SPIKE_LEN

        if u < SPIKE_UP:
            return top, "up"
        u -= SPIKE_UP
        if u < SPIKE_WARN:
            return top, "warn"
        u -= SPIKE_WARN
        if u < SPIKE_SLAM:
            k = u / SPIKE_SLAM
            return top + (low - top) * k * k, "slam"
        u -= SPIKE_SLAM
        if u < SPIKE_DOWN:
            return low, "down"
        u -= SPIKE_DOWN
        k = min(1.0, u / SPIKE_RISE)
        k = k * k * (3 - 2 * k)
        return low + (top - low) * k, "rise"

    def tips_at(self, clock):
        plate, phase = self.plate_at(clock)
        return plate - SPIKE_LEN, phase

    def blocking_at(self, clock):
        return self.tips_at(clock)[0] <= SPIKE_CRUSH_Y

    def box(self, maze):
        cx, cz = maze.centre(self.cell)
        half = CELL / 2.0 - SPIKE_INSET
        return (cx - half, cz - half, cx + half, cz + half)


def build_spike_list():
    lst = glGenLists(1)
    glNewList(lst, GL_COMPILE)

    half = CELL / 2.0 - 0.12
    thick = 0.16

    glBegin(GL_QUADS)
    glNormal3f(0, -1, 0)
    for x, z in ((-half, -half), (half, -half), (half, half), (-half, half)):
        glVertex3f(x, 0.0, z)
    glNormal3f(0, 1, 0)
    for x, z in ((-half, half), (half, half), (half, -half), (-half, -half)):
        glVertex3f(x, thick, z)
    for nx, nz, corners in (
            (0, -1, ((-half, -half), (half, -half))),
            (0, 1, ((half, half), (-half, half))),
            (-1, 0, ((-half, half), (-half, -half))),
            (1, 0, ((half, -half), (half, half)))):
        glNormal3f(nx, 0, nz)
        (x0, z0), (x1, z1) = corners
        glVertex3f(x0, 0.0, z0)
        glVertex3f(x1, 0.0, z1)
        glVertex3f(x1, thick, z1)
        glVertex3f(x0, thick, z0)
    glEnd()

    step = (2 * half) / SPIKE_GRID
    base = step * 0.42
    glBegin(GL_TRIANGLES)
    for i in range(SPIKE_GRID):
        for j in range(SPIKE_GRID):
            cx = -half + (i + 0.5) * step
            cz = -half + (j + 0.5) * step
            ring = [(cx - base, cz - base), (cx + base, cz - base),
                    (cx + base, cz + base), (cx - base, cz + base)]
            apex = np.array([cx, -SPIKE_LEN, cz])
            for k in range(4):
                ax, az = ring[k]
                bx, bz = ring[(k + 1) % 4]
                a = np.array([ax, 0.0, az])
                b = np.array([bx, 0.0, bz])
                nrm = np.cross(b - a, apex - a)
                length = np.linalg.norm(nrm)
                if length < EPS:
                    continue
                nrm /= length
                mid = (a + b + apex) / 3.0
                if nrm @ (mid - np.array([cx, mid[1], cz])) < 0:
                    nrm = -nrm
                glNormal3fv(nrm)
                glVertex3fv(a)
                glVertex3fv(b)
                glVertex3fv(apex)
    glEnd()

    glEndList()
    return lst


class Artefact:
    def __init__(self, cell, kind):
        self.cell = cell
        self.kind = kind
        self.spec = KINDS[kind]
        self.alive = True
        self.cooldown = 0.0
        self.phase = random.uniform(0, math.tau)

    @property
    def colour(self):
        return self.spec["colour"]


def populate(maze, rng):
    n = maze.n
    taken = {maze.start, maze.exit}
    out = []
    telegraph = set()

    def place(kind, cell):
        if cell in taken or not maze.inside(cell):
            return False
        taken.add(cell)
        out.append(Artefact(cell, kind))
        return True

    def pick(pools, count):
        chosen = []
        for pool in pools:
            if len(chosen) >= count:
                break
            free = [c for c in pool if c not in taken and c not in chosen]
            rng.shuffle(free)
            chosen.extend(free[:count - len(chosen)])
        return chosen

    depth = maze.branch_depth
    anywhere = maze.cells()
    off_path = [c for c in anywhere if depth.get(c, 99) > 0]
    shallow = [c for c in off_path if depth[c] in (1, 2)]
    deep = [c for c in off_path if depth.get(c, 0) >= 2]

    body = maze.path[2:-2]
    on_path_target = max(3, n // 4)
    stride = max(4, len(body) // on_path_target) if body else 1
    for cell in body[::stride]:
        place("haste", cell)

    roots = []
    for cell in maze.path:
        for nb in maze.neighbours(cell):
            if nb not in maze.path_set:
                roots.append(nb)
    rng.shuffle(roots)
    decoys = 0
    for root in roots:
        if decoys >= max(3, n // 4):
            break
        branch = maze.branch_from(root)
        if len(branch) < 3:
            continue
        mouth = sorted(branch, key=lambda c: depth.get(c, 99))[:2]
        placed = [place("haste", c) for c in mouth]
        if any(placed):
            decoys += 1

    candidates = [c for c in maze.dead_ends if depth.get(c, 0) >= 3]
    rng.shuffle(candidates)
    for cell in candidates[:max(2, n // 6)]:
        if not place("banish", cell):
            continue
        for nb in maze.neighbours(cell):
            if depth.get(nb, 0) < depth[cell]:
                telegraph.add(nb)

    for cell in pick([shallow, off_path], max(2, n // 4)):
        place("mire", cell)
    for cell in pick([maze.path[3:-3] + deep, anywhere], 2):
        place("void", cell)
    for cell in pick([deep, off_path, anywhere], 2):
        place("mirror", cell)
    for cell in pick([deep, off_path, anywhere], max(1, n // 8)):
        place("amnesia", cell)

    for cell in pick([deep, off_path, anywhere], 2):
        place("compass", cell)
    for cell in pick([off_path, anywhere], 3):
        place("flare", cell)
    for cell in pick([off_path, anywhere], 1):
        place("survey", cell)
    for cell in pick([maze.path[4:-4], maze.path[1:-1], anywhere], 2):
        place("chrono", cell)

    def straight(cell):
        if maze.degree(cell) != 2:
            return False
        ways = maze.exits(cell)
        return FLIP[ways[0]] == ways[1]

    forbidden = {maze.start, maze.exit}
    for end in (maze.start, maze.exit):
        forbidden.update(maze.neighbours(end))

    runs = [c for c in maze.cells()
            if straight(c) and c not in forbidden and c not in taken]
    on_path = [c for c in runs if c in maze.path_set]
    elsewhere = [c for c in runs if c not in maze.path_set]
    rng.shuffle(on_path)
    rng.shuffle(elsewhere)

    spikes = []
    claimed = set()

    def add_spike(cell, limit):
        if len(spikes) >= limit or cell in claimed:
            return
        if any(nb in claimed for nb in maze.neighbours(cell)):
            return
        claimed.add(cell)
        taken.add(cell)
        spikes.append(SpikeTrap(cell, rng.uniform(0, SPIKE_CYCLE)))

    want_path = max(2, n // 4)
    for cell in on_path:
        add_spike(cell, want_path)
    for cell in elsewhere:
        add_spike(cell, want_path + max(1, n // 6))

    return out, telegraph, spikes


def load_texture(name, wrap=GL_REPEAT):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        raise SystemExit(
            "missing texture %r\n"
            "expected these files beside %s:\n    %s"
            % (name, os.path.basename(__file__), "  ".join(TEXTURE_FILES)))

    surface = pygame.image.load(path).convert_alpha()
    dump = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
    data = dump(surface, "RGBA", True)

    texid = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texid)
    gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGBA,
                      surface.get_width(), surface.get_height(),
                      GL_RGBA, GL_UNSIGNED_BYTE, data)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    return texid


def quad_grid(origin, u_vec, v_vec, nu, nv, normal, u_reps, v_reps):
    ox, oy, oz = origin
    ux, uy, uz = u_vec
    vx, vy, vz = v_vec
    glNormal3f(*normal)
    for i in range(nu):
        for j in range(nv):
            s0, s1 = i / nu, (i + 1) / nu
            t0, t1 = j / nv, (j + 1) / nv
            for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1)):
                glTexCoord2f(s * u_reps, t * v_reps)
                glVertex3f(ox + ux * s + vx * t,
                           oy + uy * s + vy * t,
                           oz + uz * s + vz * t)


def box_faces(x0, z0, x1, z1, height):
    dx, dz = x1 - x0, z1 - z0
    nh = 4
    nx = max(1, int(round(dx / 1.0)))
    nz = max(1, int(round(dz / 1.0)))
    up = (0, height, 0)
    vr = height / 2.0

    quad_grid((x0, 0, z0), (0, 0, dz), up, nz, nh, (-1, 0, 0), dz / 2.0, vr)
    quad_grid((x1, 0, z1), (0, 0, -dz), up, nz, nh, (1, 0, 0), dz / 2.0, vr)
    quad_grid((x1, 0, z0), (-dx, 0, 0), up, nx, nh, (0, 0, -1), dx / 2.0, vr)
    quad_grid((x0, 0, z1), (dx, 0, 0), up, nx, nh, (0, 0, 1), dx / 2.0, vr)
    quad_grid((x0, height, z0), (dx, 0, 0), (0, 0, dz), nx, nz, (0, 1, 0),
              dx / 2.0, dz / 2.0)


def build_maze_lists(maze, boxes):
    walls = glGenLists(1)
    glNewList(walls, GL_COMPILE)
    glBegin(GL_QUADS)
    for x0, z0, x1, z1 in boxes:
        box_faces(x0, z0, x1, z1, WALL_H)
    glEnd()
    glEndList()

    floor = glGenLists(1)
    glNewList(floor, GL_COMPILE)
    glBegin(GL_QUADS)
    for cell in maze.cells():
        if cell == maze.exit:
            continue
        x0, z0 = cell[0] * CELL, cell[1] * CELL
        quad_grid((x0, 0, z0), (CELL, 0, 0), (0, 0, CELL), 4, 4, (0, 1, 0), 1, 1)
    glEnd()
    glEndList()

    ceiling = glGenLists(1)
    glNewList(ceiling, GL_COMPILE)
    glBegin(GL_QUADS)
    for cell in maze.cells():
        x0, z0 = cell[0] * CELL, cell[1] * CELL
        quad_grid((x0, CEIL_H, z0), (CELL, 0, 0), (0, 0, CELL), 3, 3,
                  (0, -1, 0), 1, 1)
    glEnd()
    glEndList()

    return walls, floor, ceiling


class TextCache:
    def __init__(self, font):
        self.font = font
        self.items = {}

    def get(self, text, colour):
        key = (text, colour)
        if key in self.items:
            return self.items[key]
        surface = self.font.render(text, True, colour)
        dump = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
        data = dump(surface, "RGBA", True)
        texid = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, texid)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA,
                     surface.get_width(), surface.get_height(), 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        entry = (texid, surface.get_width(), surface.get_height())
        if len(self.items) > 400:
            self.purge()
        self.items[key] = entry
        return entry

    def purge(self):
        for texid, _, _ in self.items.values():
            glDeleteTextures([texid])
        self.items.clear()


def draw_text(cache, text, x, y, screen_h, colour=(235, 235, 240), alpha=1.0,
              scale=1.0, centre=False, right=False):
    texid, w, h = cache.get(text, colour)
    w, h = w * scale, h * scale
    if centre:
        x -= w / 2.0
    elif right:
        x -= w
    top = screen_h - y
    glBindTexture(GL_TEXTURE_2D, texid)
    glColor4f(1, 1, 1, alpha)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 0); glVertex2f(x, top - h)
    glTexCoord2f(1, 0); glVertex2f(x + w, top - h)
    glTexCoord2f(1, 1); glVertex2f(x + w, top)
    glTexCoord2f(0, 1); glVertex2f(x, top)
    glEnd()
    return h


class Game:
    def __init__(self, size):
        self.width, self.height = size
        self.grid = GRID_DEFAULT
        self.rng = random.Random()

        self.tex = {name.split(".")[0]: load_texture(
            name, GL_CLAMP_TO_EDGE if name in ("exit.png", "glow.png",
                                               "path_hint.png") else GL_REPEAT)
            for name in TEXTURE_FILES}

        self.solids = {
            "tetra": solid_list(tetrahedron(), 0.30),
            "cube": solid_list(cube(), 0.28),
            "octa": solid_list(octahedron(), 0.34),
            "dodeca": solid_list(dodecahedron(), 0.30),
            "icosa": solid_list(icosahedron(), 0.31),
        }
        self.spike_list = build_spike_list()

        font = pygame.font.SysFont("dejavusansmono,consolas,monospace", 19)
        big = pygame.font.SysFont("dejavusansmono,consolas,monospace", 40, bold=True)
        self.text = TextCache(font)
        self.big = TextCache(big)

        self.lists = None
        self.best = self.load_best()
        self.show_legend = True
        self.map_open = False
        self.captured = True
        self.new_maze()

    def load_best(self):
        try:
            with open(SCORES) as handle:
                return {int(k): float(v) for k, v in json.load(handle).items()}
        except (OSError, ValueError, TypeError):
            return {}

    def save_best(self):
        try:
            with open(SCORES, "w") as handle:
                json.dump({str(k): round(v, 3) for k, v in self.best.items()},
                          handle, indent=2)
        except OSError:
            pass

    def new_maze(self, seed=None):
        if self.lists:
            for lst in self.lists:
                glDeleteLists(lst, 1)
        self.rng = random.Random(seed)
        self.maze = Maze(self.grid, self.rng)
        self.boxes = self.maze.wall_boxes()
        self.lists = build_maze_lists(self.maze, self.boxes)
        self.index_boxes()
        self.layout, self.telegraph, self.spikes = populate(self.maze, self.rng)
        self.restart()

    def index_boxes(self):
        self.grid_boxes = {}
        pad = PLAYER_R + 0.05
        for box in self.boxes:
            x0, z0, x1, z1 = box
            cx0 = int(math.floor((x0 - pad) / CELL))
            cx1 = int(math.floor((x1 + pad) / CELL))
            cy0 = int(math.floor((z0 - pad) / CELL))
            cy1 = int(math.floor((z1 + pad) / CELL))
            for cy in range(cy0, cy1 + 1):
                for cx in range(cx0, cx1 + 1):
                    self.grid_boxes.setdefault((cx, cy), []).append(box)

    def restart(self):
        self.px, self.pz = self.maze.centre(self.maze.start)
        self.yaw = 180.0 if self.maze.open(self.maze.start, SOUTH) else 90.0
        self.pitch = -4.0
        self.clock = 0.0
        self.chrono_offset = 0.0
        self.state = "play"
        self.finished = None

        self.haste = self.mired = self.mirror = self.dark = self.chrono = 0.0
        self.spin_left = 0.0
        self.spin_target = 0.0
        self.hurt = 0.0
        self.spike_clock = 0.0
        for trap in self.spikes:
            trap.blocking = trap.was_blocking = trap.blocking_at(0.0)

        self.arrows = 2
        self.flares = 2
        self.surveys = 1
        self.map_left = MAP_TIME
        self.arrow_left = 0.0
        self.arrow_dir = None
        self.saved = 0.0
        self.dropped = []
        self.visited = {self.maze.start}
        self.survey_t = -1.0
        self.banner = None
        self.banner_left = 0.0
        self.identified = set()
        for art in self.layout:
            art.alive = True
            art.cooldown = TRAP_COOLDOWN if art.cell == self.maze.start else 0.0

    def blocked(self, x, z):
        span = self.maze.n * CELL
        if not (0.0 < x < span and 0.0 < z < span):
            return True

        cx, cy = self.maze.cell_at(x, z)
        r2 = PLAYER_R * PLAYER_R
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for x0, z0, x1, z1 in self.grid_boxes.get((cx + dx, cy + dy), ()):
                    nx = min(max(x, x0), x1)
                    nz = min(max(z, z0), z1)
                    ddx, ddz = x - nx, z - nz
                    if ddx * ddx + ddz * ddz < r2:
                        return True

        for trap in self.spikes:
            if trap.blocking and self.overlaps_spike(trap, x, z):
                return True
        return False

    def overlaps_spike(self, trap, x, z):
        x0, z0, x1, z1 = trap.box(self.maze)
        nx = min(max(x, x0), x1)
        nz = min(max(z, z0), z1)
        return (x - nx) ** 2 + (z - nz) ** 2 < PLAYER_R * PLAYER_R

    def slide(self, dx, dz):
        nx = self.px + dx
        if not self.blocked(nx, self.pz):
            self.px = nx
        nz = self.pz + dz
        if not self.blocked(self.px, nz):
            self.pz = nz

    def say(self, text, colour):
        self.banner = (text, colour)
        self.banner_left = BANNER_TIME

    def revealed(self, art):
        return art.kind in self.identified

    def trigger(self, art):
        kind = art.kind
        spec = art.spec
        self.identified.add(kind)
        self.say(spec["banner"], tuple(int(c * 255) for c in spec["colour"]))

        if kind == "haste":
            self.haste = HASTE_TIME
        elif kind == "chrono":
            self.chrono = CHRONO_TIME
        elif kind == "compass":
            self.arrows += 1
        elif kind == "flare":
            self.flares += 1
        elif kind == "survey":
            self.surveys += 1
        elif kind == "mire":
            self.mired = MIRED_TIME
        elif kind == "mirror":
            self.mirror = MIRROR_TIME
        elif kind == "void":
            self.dark = BLACKOUT_TIME
            self.spin_left = SPIN_TIME
            self.spin_target = 90.0 * self.rng.choice((-1, 1))
        elif kind == "amnesia":
            self.visited = {self.maze.cell_at(self.px, self.pz)}
        elif kind == "banish":
            self.px, self.pz = self.maze.centre(self.maze.start)
            self.haste = self.mired = 0.0

        if spec["good"]:
            art.alive = False
        else:
            art.cooldown = TRAP_COOLDOWN

    def use_arrow(self):
        if self.arrows <= 0 or self.state != "play":
            return
        here = self.maze.cell_at(self.px, self.pz)
        if not self.maze.inside(here):
            return
        self.arrows -= 1
        self.arrow_left = ARROW_TIME
        self.say("THE WAY IS SHOWN", (255, 90, 70))

    def check_spikes(self):
        caught = False
        for trap in self.spikes:
            now = trap.blocking_at(self.spike_clock)
            if (now and not trap.was_blocking and self.state == "play"
                    and self.overlaps_spike(trap, self.px, self.pz)):
                caught = True
            trap.was_blocking = now
            trap.blocking = now

        if caught:
            self.hurt = 0.9
            self.haste = self.mired = 0.0
            self.arrow_left = 0.0
            self.px, self.pz = self.maze.centre(self.maze.start)
            self.say("IMPALED", (255, 60, 50))

    def route_heading(self):
        here = self.maze.cell_at(self.px, self.pz)
        if not self.maze.inside(here) or here == self.maze.exit:
            return None
        route = self.maze.route(here)
        if len(route) < 2:
            return None
        nxt = route[1]
        return float(nxt[0] - here[0]), float(nxt[1] - here[1])

    def drop_flare(self):
        if self.flares <= 0 or self.state != "play":
            return
        self.flares -= 1
        self.dropped.append((self.px, self.pz, self.rng.uniform(0, math.tau)))
        if len(self.dropped) > 6:
            self.dropped.pop(0)
        self.say("FLARE DROPPED", (255, 160, 60))

    def start_survey(self):
        if self.surveys <= 0 or self.state != "play" or self.survey_t >= 0:
            return
        self.surveys -= 1
        self.survey_t = 0.0
        self.say("THE VAULT FROM ABOVE", (190, 235, 255))

    def look(self, dx, dy):
        if self.survey_t >= 0:
            return
        flip = -1.0 if self.mirror > 0 else 1.0
        self.yaw = (self.yaw + dx * MOUSE_SENS * flip) % 360.0
        self.pitch = max(-PITCH_LIMIT, min(PITCH_LIMIT,
                                           self.pitch - dy * MOUSE_SENS))

    def update(self, dt, keys):
        for name in ("haste", "mired", "mirror", "dark", "chrono"):
            setattr(self, name, max(0.0, getattr(self, name) - dt))
        self.arrow_left = max(0.0, self.arrow_left - dt)
        self.banner_left = max(0.0, self.banner_left - dt)
        self.hurt = max(0.0, self.hurt - dt)
        if self.state != "won":
            self.spike_clock += dt
        self.check_spikes()
        for art in self.layout:
            art.cooldown = max(0.0, art.cooldown - dt)
            art.phase += dt * 1.6

        if self.spin_left > 0:
            take = min(dt, self.spin_left)
            self.yaw = (self.yaw + self.spin_target * (take / SPIN_TIME)) % 360.0
            self.spin_left -= take

        if self.state == "won":
            return

        if self.chrono <= 0:
            self.clock += dt
        else:
            self.saved += dt

        self.arrow_dir = self.route_heading() if self.arrow_left > 0 else None

        if self.survey_t >= 0:
            self.survey_t += dt
            if self.survey_t > SURVEY_RISE * 2 + SURVEY_HOLD:
                self.survey_t = -1.0
            return

        speed = WALK
        if self.haste > 0:
            speed *= HASTE
        if self.mired > 0:
            speed *= MIRED
        if keys[K_LSHIFT] or keys[K_RSHIFT]:
            speed *= SPRINT

        rad = math.radians(self.yaw)
        fx, fz = math.sin(rad), -math.cos(rad)
        rx, rz = math.cos(rad), math.sin(rad)
        if self.mirror > 0:
            rx, rz = -rx, -rz

        mx = mz = 0.0
        if keys[K_w]:
            mx += fx; mz += fz
        if keys[K_s]:
            mx -= fx; mz -= fz
        if keys[K_d]:
            mx += rx; mz += rz
        if keys[K_a]:
            mx -= rx; mz -= rz
        length = math.hypot(mx, mz)
        if length > EPS:
            self.slide(mx / length * speed * dt, mz / length * speed * dt)

        here = self.maze.cell_at(self.px, self.pz)
        self.visited.add(here)
        for art in self.layout:
            if art.alive and art.cooldown <= 0 and art.cell == here:
                cx, cz = self.maze.centre(here)
                if math.hypot(self.px - cx, self.pz - cz) < CELL * 0.34:
                    self.trigger(art)

        if here == self.maze.exit:
            cx, cz = self.maze.centre(here)
            if math.hypot(self.px - cx, self.pz - cz) < CELL * 0.35:
                self.win()

    def win(self):
        self.state = "won"
        self.finished = self.clock
        record = self.best.get(self.grid)
        self.record = record is None or self.clock < record
        if self.record:
            self.best[self.grid] = self.clock
            self.save_best()

    def survey_blend(self):
        if self.survey_t < 0:
            return 0.0
        up = min(1.0, self.survey_t / SURVEY_RISE)
        down = min(1.0, max(0.0, (self.survey_t - SURVEY_RISE - SURVEY_HOLD)
                            / SURVEY_RISE))
        k = up * (1.0 - down)
        return k * k * (3 - 2 * k)

    def camera(self):
        eye = [self.px, EYE, self.pz]
        pitch = self.pitch
        k = self.survey_blend()
        if k > 0.0:
            eye[1] = EYE + k * (self.grid * CELL * 0.85 + CEIL_H)
            pitch = self.pitch + k * (-89.0 - self.pitch)
        rad, prad = math.radians(self.yaw), math.radians(pitch)
        fx = math.sin(rad) * math.cos(prad)
        fy = math.sin(prad)
        fz = -math.cos(rad) * math.cos(prad)
        return eye, (fx, fy, fz)

    def ceiling_alpha(self):
        return 1.0 - self.survey_blend()

    def bind_lights(self, eye, forward, survey):
        if self.dark > 0 and survey <= 0.0:
            glDisable(GL_LIGHT0)
        elif survey > 0.0:
            glEnable(GL_LIGHT0)
            glLightfv(GL_LIGHT0, GL_POSITION, (0.35, 1.0, 0.25, 0.0))
            glLightf(GL_LIGHT0, GL_SPOT_CUTOFF, 180.0)
            glLightf(GL_LIGHT0, GL_CONSTANT_ATTENUATION, 1.0)
            glLightf(GL_LIGHT0, GL_LINEAR_ATTENUATION, 0.0)
            glLightf(GL_LIGHT0, GL_QUADRATIC_ATTENUATION, 0.0)
        else:
            glEnable(GL_LIGHT0)
            glLightfv(GL_LIGHT0, GL_POSITION, (eye[0], eye[1], eye[2], 1.0))
            glLightfv(GL_LIGHT0, GL_SPOT_DIRECTION, forward)
            glLightf(GL_LIGHT0, GL_SPOT_CUTOFF, 57.0)
            glLightf(GL_LIGHT0, GL_SPOT_EXPONENT, 8.0)
            glLightf(GL_LIGHT0, GL_CONSTANT_ATTENUATION, 0.55)
            glLightf(GL_LIGHT0, GL_LINEAR_ATTENUATION, 0.10)
            glLightf(GL_LIGHT0, GL_QUADRATIC_ATTENUATION, 0.014)

        ambient = 0.042 + survey * 0.38
        glLightModelfv(GL_LIGHT_MODEL_AMBIENT,
                       (ambient, ambient, ambient * 1.2, 1))

        glows = []
        for x, z, _ in self.dropped:
            glows.append((x, 0.55, z, (1.0, 0.52, 0.16), FLARE_GAIN, FLARE_FALLOFF))
        for art in self.layout:
            if not art.alive:
                continue
            cx, cz = self.maze.centre(art.cell)
            if abs(cx - eye[0]) > CELL * 2.5 or abs(cz - eye[2]) > CELL * 2.5:
                continue
            glows.append((cx, 0.85, cz, self.artefact_colour(art),
                          ARTEFACT_GAIN, ARTEFACT_FALLOFF))
        glows.sort(key=lambda g: (g[0] - eye[0]) ** 2 + (g[2] - eye[2]) ** 2)

        for slot in range(7):
            light = GL_LIGHT1 + slot
            if slot >= len(glows):
                glDisable(light)
                continue
            x, y, z, colour, gain, (att_c, att_l, att_q) = glows[slot]
            glEnable(light)
            glLightfv(light, GL_POSITION, (x, y, z, 1.0))
            glLightfv(light, GL_DIFFUSE, tuple(c * gain for c in colour) + (1.0,))
            glLightfv(light, GL_AMBIENT, (0, 0, 0, 1))
            glLightf(light, GL_CONSTANT_ATTENUATION, att_c)
            glLightf(light, GL_LINEAR_ATTENUATION, att_l)
            glLightf(light, GL_QUADRATIC_ATTENUATION, att_q)

    def draw_decal(self, x, z, radius, colour, alpha, y=0.02, tex="glow"):
        glBindTexture(GL_TEXTURE_2D, self.tex[tex])
        glColor4f(colour[0], colour[1], colour[2], alpha)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex3f(x - radius, y, z - radius)
        glTexCoord2f(1, 0); glVertex3f(x + radius, y, z - radius)
        glTexCoord2f(1, 1); glVertex3f(x + radius, y, z + radius)
        glTexCoord2f(0, 1); glVertex3f(x - radius, y, z + radius)
        glEnd()

    def draw_billboard(self, x, y, z, radius, colour, alpha):
        glBindTexture(GL_TEXTURE_2D, self.tex["glow"])
        glColor4f(colour[0], colour[1], colour[2], alpha)
        mv = glGetFloatv(GL_MODELVIEW_MATRIX)
        rx, ry, rz = mv[0][0], mv[1][0], mv[2][0]
        ux, uy, uz = mv[0][1], mv[1][1], mv[2][1]
        glBegin(GL_QUADS)
        for s, t, du, dv in ((0, 0, -1, -1), (1, 0, 1, -1), (1, 1, 1, 1), (0, 1, -1, 1)):
            glTexCoord2f(s, t)
            glVertex3f(x + (rx * du + ux * dv) * radius,
                       y + (ry * du + uy * dv) * radius,
                       z + (rz * du + uz * dv) * radius)
        glEnd()

    def draw_arrow(self, x, z, heading, radius, colour, alpha, y=0.05):
        hx, hz = heading
        length = math.hypot(hx, hz) or 1.0
        fx, fz = hx / length, hz / length
        rx, rz = fz, -fx
        glBindTexture(GL_TEXTURE_2D, self.tex["path_hint"])
        glColor4f(colour[0], colour[1], colour[2], alpha)
        glBegin(GL_QUADS)
        for s, t in ((0, 0), (1, 0), (1, 1), (0, 1)):
            u, v = (s * 2 - 1) * radius, (t * 2 - 1) * radius
            glTexCoord2f(s, t)
            glVertex3f(x + rx * u + fx * v, y, z + rz * u + fz * v)
        glEnd()

    def artefact_colour(self, art):
        return art.colour if art.kind in self.identified else UNKNOWN_COLOUR

    def render_world(self):
        walls, floor, ceiling = self.lists
        eye, forward = self.camera()
        survey = self.survey_blend()

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(FOV, self.width / float(self.height), 0.08, 400.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(eye[0], eye[1], eye[2],
                  eye[0] + forward[0], eye[1] + forward[1], eye[2] + forward[2],
                  0, 1, 0)

        density = FOG_BLACKOUT if self.dark > 0 else FOG_NORMAL
        glFogf(GL_FOG_DENSITY, density + survey * (FOG_SURVEY - density))
        self.bind_lights(eye, forward, survey)

        glEnable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_DEPTH_TEST)
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)
        glColor4f(1, 1, 1, 1)

        glBindTexture(GL_TEXTURE_2D, self.tex["wall"])
        glCallList(walls)
        glBindTexture(GL_TEXTURE_2D, self.tex["floor"])
        glCallList(floor)

        alpha = self.ceiling_alpha()
        if alpha > 0.01:
            if alpha < 0.99:
                glEnable(GL_BLEND)
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                glDepthMask(GL_FALSE)
            glColor4f(1, 1, 1, alpha)
            glBindTexture(GL_TEXTURE_2D, self.tex["ceiling"])
            glCallList(ceiling)
            glDepthMask(GL_TRUE)
            glDisable(GL_BLEND)
            glColor4f(1, 1, 1, 1)

        glDisable(GL_TEXTURE_2D)
        for trap in self.spikes:
            cx, cz = self.maze.centre(trap.cell)
            if abs(cx - eye[0]) > CELL * 6 or abs(cz - eye[2]) > CELL * 6:
                continue
            plate, phase = trap.plate_at(self.spike_clock)
            shudder = 0.0
            if phase == "warn":
                shudder = 0.035 * math.sin(self.spike_clock * 78.0)
            glPushMatrix()
            glTranslatef(cx + shudder, plate, cz)
            if phase in ("slam", "down"):
                glColor4f(0.60, 0.50, 0.48, 1.0)
            else:
                glColor4f(0.44, 0.45, 0.49, 1.0)
            glCallList(self.spike_list)
            glPopMatrix()
        glColor4f(1, 1, 1, 1)
        glEnable(GL_TEXTURE_2D)

        glDisable(GL_LIGHTING)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glDepthMask(GL_FALSE)

        for trap in self.spikes:
            plate, phase = trap.plate_at(self.spike_clock)
            if phase not in ("warn", "slam", "down"):
                continue
            cx, cz = self.maze.centre(trap.cell)
            if phase == "warn":
                glow = 0.30 + 0.30 * math.sin(self.spike_clock * 26.0)
            else:
                glow = 0.55
            self.draw_decal(cx, cz, CELL * 0.46, (1.0, 0.10, 0.06), glow, 0.03)

        ex, ez = self.maze.centre(self.maze.exit)
        pulse = 0.72 + 0.28 * math.sin(pygame.time.get_ticks() * 0.0022)
        self.draw_decal(ex, ez, CELL * 0.5, (1, 1, 1), pulse, 0.015, "exit")
        self.draw_decal(ex, ez, CELL * 0.9, (0.35, 1.0, 0.75), 0.32 * pulse, 0.02)
        sx, sz = self.maze.centre(self.maze.start)
        self.draw_decal(sx, sz, CELL * 0.45, (0.45, 0.65, 1.0), 0.30, 0.02)

        for cell in self.telegraph:
            cx, cz = self.maze.centre(cell)
            beat = 0.30 + 0.22 * math.sin(pygame.time.get_ticks() * 0.006)
            self.draw_decal(cx, cz, CELL * 0.42, (1.0, 0.12, 0.12), beat)

        if self.arrow_left > 0 and self.arrow_dir:
            rad = math.radians(self.yaw)
            ax, az = self.px, self.pz
            for reach in (2.4, 1.6, 0.9):
                tx = self.px + math.sin(rad) * reach
                tz = self.pz - math.cos(rad) * reach
                if not self.blocked(tx, tz):
                    ax, az = tx, tz
                    break
            fade = min(1.0, self.arrow_left / 0.8)
            beat = 0.70 + 0.30 * math.sin(pygame.time.get_ticks() * 0.007)
            self.draw_decal(ax, az, CELL * 0.42, (1.0, 0.20, 0.15),
                            0.22 * beat * fade, 0.04)
            self.draw_arrow(ax, az, self.arrow_dir, CELL * 0.30,
                            (1.0, 0.16, 0.12), beat * fade, 0.05)

        for x, z, ph in self.dropped:
            flick = 0.75 + 0.25 * math.sin(pygame.time.get_ticks() * 0.011 + ph)
            self.draw_decal(x, z, 1.1, (1.0, 0.55, 0.18), 0.55 * flick, 0.03)
            self.draw_billboard(x, 0.45, z, 0.36, (1.0, 0.62, 0.22), 0.95 * flick)

        for art in self.layout:
            if not art.alive:
                continue
            cx, cz = self.maze.centre(art.cell)
            colour = self.artefact_colour(art)
            beat = 0.6 + 0.4 * math.sin(art.phase * 1.7)
            dim = 0.35 if art.cooldown > 0 else 1.0
            self.draw_decal(cx, cz, CELL * 0.30, colour, 0.24 * beat * dim)
            self.draw_billboard(cx, 0.95, cz, 0.62, colour, 0.20 * beat * dim)

        glDisable(GL_TEXTURE_2D)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_TRUE)
        for art in self.layout:
            if not art.alive:
                continue
            cx, cz = self.maze.centre(art.cell)
            colour = self.artefact_colour(art)
            dim = 0.4 if art.cooldown > 0 else 1.0
            glPushMatrix()
            glTranslatef(cx, 0.95 + 0.14 * math.sin(art.phase), cz)
            glRotatef(math.degrees(art.phase) * 0.5, 0.25, 1, 0.15)
            glColor4f(colour[0] * dim, colour[1] * dim, colour[2] * dim, 1.0)
            glCallList(self.solids[art.spec["solid"]])
            glColor4f(0.03, 0.03, 0.04, 1)
            glLineWidth(1.5)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glCallList(self.solids[art.spec["solid"]])
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
            glPopMatrix()

        glDisable(GL_BLEND)
        glEnable(GL_TEXTURE_2D)

    def begin_hud(self):
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, self.width, 0, self.height, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glDisable(GL_FOG)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_TEXTURE_2D)

    def end_hud(self):
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_FOG)
        glDisable(GL_BLEND)

    def panel(self, x, y, w, h, colour=(0, 0, 0), alpha=0.42):
        glDisable(GL_TEXTURE_2D)
        glColor4f(colour[0], colour[1], colour[2], alpha)
        top = self.height - y
        glBegin(GL_QUADS)
        glVertex2f(x, top - h); glVertex2f(x + w, top - h)
        glVertex2f(x + w, top); glVertex2f(x, top)
        glEnd()
        glEnable(GL_TEXTURE_2D)

    @staticmethod
    def stamp(seconds):
        return "%02d:%05.2f" % (int(seconds // 60), seconds % 60)

    def render_hud(self):
        self.begin_hud()
        cell = self.maze.cell_at(self.px, self.pz)
        h = self.height

        if self.chrono > 0:
            pulse = 0.09 + 0.05 * math.sin(pygame.time.get_ticks() * 0.006)
            self.panel(0, 0, self.width, h, colour=(0.40, 0.82, 1.0), alpha=pulse)

        if self.hurt > 0:
            self.panel(0, 0, self.width, h, colour=(0.75, 0.05, 0.04),
                       alpha=0.42 * min(1.0, self.hurt / 0.8))

        self.panel(14, 14, 268, 104)
        clock_colour = (150, 220, 255) if self.chrono > 0 else (240, 240, 245)
        draw_text(self.text, "TIME  %s" % self.stamp(self.clock), 26, 24, h,
                  clock_colour)
        draw_text(self.text, "CELL  %2d, %-2d  of %d" % (cell[0], cell[1], self.grid),
                  26, 48, h, (205, 205, 215))
        draw_text(self.text, "POS   %6.1f, %-6.1f" % (self.px, self.pz),
                  26, 70, h, (160, 160, 175))
        best = self.best.get(self.grid)
        draw_text(self.text, "BEST  %s" % (self.stamp(best) if best else "--:--.--"),
                  26, 92, h, (200, 180, 120))

        effects = []
        if self.chrono > 0:
            effects.append(("TIME FROZEN  %.1f  (-%.1fs)" % (self.chrono, self.saved),
                            (140, 225, 255)))
        elif self.saved > 0.05:
            effects.append(("clock saved  -%.1fs" % self.saved, (110, 165, 195)))
        if self.arrow_left > 0:
            effects.append(("ARROW  %.1f" % self.arrow_left, (255, 110, 90)))
        if self.haste > 0:
            effects.append(("HASTE  %.1f" % self.haste, (110, 255, 150)))
        if self.mired > 0:
            effects.append(("MIRED  %.1f" % self.mired, (210, 160, 80)))
        if self.mirror > 0:
            effects.append(("MIRRORED  %.1f" % self.mirror, (90, 240, 240)))
        if self.dark > 0:
            effects.append(("BLACKOUT  %.1f" % self.dark, (200, 130, 255)))
        for k, (label, colour) in enumerate(effects):
            draw_text(self.text, label, 26, 128 + k * 24, h, colour)

        if self.show_legend and not self.map_open:
            rows = [("W A S D", "walk", None),
                    ("mouse", "look", None),
                    ("SHIFT", "sprint", None),
                    ("H", "arrow to exit", ("x%d" % self.arrows, self.arrows > 0)),
                    ("F", "drop a flare", ("x%d" % self.flares, self.flares > 0)),
                    ("SPACE", "survey vault", ("x%d" % self.surveys, self.surveys > 0)),
                    ("TAB", "hold for map",
                     ("%.0fs" % self.map_left, self.map_left > 0)),
                    ("R", "restart vault", None),
                    ("N", "a new vault", None),
                    ("[  ]", "resize grid", None),
                    ("ESC", "free mouse", None),
                    ("F1", "hide this", None)]
            pw = 366
            px = self.width - pw - 14
            self.panel(px, 14, pw, 30 + len(rows) * 22, alpha=0.46)
            for k, (key, what, badge) in enumerate(rows):
                y = 26 + k * 22
                draw_text(self.text, key, px + 14, y, h, (245, 230, 160))
                draw_text(self.text, what, px + 108, y, h, (195, 200, 212))
                if badge is not None:
                    label, stocked = badge
                    colour = (120, 245, 165) if stocked else (120, 120, 130)
                    draw_text(self.text, label, px + pw - 18, y, h, colour,
                              right=True)
        else:
            line = "ARROW %d   FLARE %d   SURVEY %d   MAP %.0fs" % (
                self.arrows, self.flares, self.surveys, self.map_left)
            pw = self.text.font.size(line)[0] + 26
            px = self.width - pw - 14
            self.panel(px, 14, pw, 30)
            draw_text(self.text, line, px + 13, 20, h, (225, 225, 235))

        if self.banner and self.banner_left > 0:
            label, colour = self.banner
            draw_text(self.big, label, self.width / 2, h * 0.30, h, colour,
                      alpha=min(1.0, self.banner_left / 0.6), centre=True)

        if self.state == "play" and self.survey_t < 0:
            glDisable(GL_TEXTURE_2D)
            glColor4f(1, 1, 1, 0.55)
            cx, cy = self.width / 2.0, self.height / 2.0
            glBegin(GL_LINES)
            glVertex2f(cx - 7, cy); glVertex2f(cx - 2, cy)
            glVertex2f(cx + 2, cy); glVertex2f(cx + 7, cy)
            glVertex2f(cx, cy - 7); glVertex2f(cx, cy - 2)
            glVertex2f(cx, cy + 2); glVertex2f(cx, cy + 7)
            glEnd()
            glEnable(GL_TEXTURE_2D)

        if not self.captured:
            draw_text(self.text, "mouse released - click to look again",
                      self.width / 2, h - 40, h, (255, 210, 120), centre=True)

        if self.state == "won":
            self.panel(self.width / 2 - 260, h * 0.36, 520, 150, alpha=0.72)
            draw_text(self.big, "THE VAULT IS CLEARED", self.width / 2,
                      h * 0.38, h, (150, 255, 200), centre=True)
            draw_text(self.text, "time  %s   on a %dx%d vault"
                      % (self.stamp(self.finished), self.grid, self.grid),
                      self.width / 2, h * 0.38 + 56, h, (235, 235, 245), centre=True)
            if self.record:
                draw_text(self.text, "a new record", self.width / 2,
                          h * 0.38 + 82, h, (255, 220, 120), centre=True)
            draw_text(self.text, "R  run it again        N  a new vault",
                      self.width / 2, h * 0.38 + 112, h, (200, 205, 215), centre=True)

        self.end_hud()

    def render_map(self):
        self.begin_hud()
        size = min(self.width, self.height) * 0.62
        step = size / self.grid
        ox = (self.width - size) / 2.0
        oy = (self.height - size) / 2.0
        top = (self.height - size) / 2.0

        glDisable(GL_TEXTURE_2D)
        glColor4f(0.02, 0.02, 0.04, 0.82)
        glBegin(GL_QUADS)
        glVertex2f(ox - 10, oy - 10); glVertex2f(ox + size + 10, oy - 10)
        glVertex2f(ox + size + 10, oy + size + 56); glVertex2f(ox - 10, oy + size + 56)
        glEnd()

        left = max(0.0, self.map_left)
        share = left / MAP_TIME
        if share > 0.5:
            gauge = (0.35, 0.95, 0.55)
        elif share > 0.2:
            gauge = (1.00, 0.78, 0.25)
        else:
            gauge = (1.00, 0.30, 0.22)
        bar_lo, bar_hi = oy + size + 12, oy + size + 28
        glColor4f(0.16, 0.17, 0.21, 0.95)
        glBegin(GL_QUADS)
        glVertex2f(ox, bar_lo); glVertex2f(ox + size, bar_lo)
        glVertex2f(ox + size, bar_hi); glVertex2f(ox, bar_hi)
        glEnd()
        if share > 0.0:
            glColor4f(gauge[0], gauge[1], gauge[2], 0.92)
            glBegin(GL_QUADS)
            glVertex2f(ox, bar_lo); glVertex2f(ox + size * share, bar_lo)
            glVertex2f(ox + size * share, bar_hi); glVertex2f(ox, bar_hi)
            glEnd()

        def screen(cx, cy):
            return ox + cx * step, oy + size - cy * step

        glBegin(GL_QUADS)
        for cell in self.visited:
            x, y = screen(cell[0], cell[1] + 1)
            glColor4f(0.20, 0.24, 0.30, 0.95)
            glVertex2f(x, y); glVertex2f(x + step, y)
            glVertex2f(x + step, y + step); glVertex2f(x, y + step)
        for art in self.layout:
            if not art.alive or art.cell not in self.visited:
                continue
            x, y = screen(art.cell[0], art.cell[1] + 1)
            c = art.colour if art.kind in self.identified else UNKNOWN_COLOUR
            glColor4f(c[0], c[1], c[2], 0.9)
            glVertex2f(x + step * 0.32, y + step * 0.32)
            glVertex2f(x + step * 0.68, y + step * 0.32)
            glVertex2f(x + step * 0.68, y + step * 0.68)
            glVertex2f(x + step * 0.32, y + step * 0.68)
        for cell, colour in ((self.maze.start, (0.40, 0.60, 1.0)),
                             (self.maze.exit, (0.35, 1.0, 0.70))):
            x, y = screen(cell[0], cell[1] + 1)
            glColor4f(colour[0], colour[1], colour[2], 0.95)
            glVertex2f(x + step * 0.2, y + step * 0.2)
            glVertex2f(x + step * 0.8, y + step * 0.2)
            glVertex2f(x + step * 0.8, y + step * 0.8)
            glVertex2f(x + step * 0.2, y + step * 0.8)
        for trap in self.spikes:
            if trap.cell not in self.visited:
                continue
            x, y = screen(trap.cell[0], trap.cell[1] + 1)
            glColor4f(0.95, 0.16, 0.12, 0.95)
            glVertex2f(x + step * 0.16, y + step * 0.40)
            glVertex2f(x + step * 0.84, y + step * 0.40)
            glVertex2f(x + step * 0.84, y + step * 0.60)
            glVertex2f(x + step * 0.16, y + step * 0.60)
        for fx, fz, ph in self.dropped:
            mx = ox + fx / CELL * step
            my = oy + size - fz / CELL * step
            r = step * 0.24
            flick = 0.80 + 0.20 * math.sin(pygame.time.get_ticks() * 0.011 + ph)
            glColor4f(1.0, 0.58, 0.18, flick)
            glVertex2f(mx, my + r)
            glVertex2f(mx + r, my)
            glVertex2f(mx, my - r)
            glVertex2f(mx - r, my)
        glEnd()

        glColor4f(0.75, 0.78, 0.88, 0.9)
        glLineWidth(2.0)
        glBegin(GL_LINES)
        for cell in self.visited:
            x, y = screen(cell[0], cell[1] + 1)
            if not self.maze.open(cell, NORTH):
                glVertex2f(x, y + step); glVertex2f(x + step, y + step)
            if not self.maze.open(cell, SOUTH):
                glVertex2f(x, y); glVertex2f(x + step, y)
            if not self.maze.open(cell, WEST):
                glVertex2f(x, y); glVertex2f(x, y + step)
            if not self.maze.open(cell, EAST):
                glVertex2f(x + step, y); glVertex2f(x + step, y + step)
        glEnd()

        px, py = ox + self.px / CELL * step, oy + size - self.pz / CELL * step
        rad = math.radians(self.yaw)
        fx, fy = math.sin(rad), math.cos(rad)
        glColor4f(1.0, 0.95, 0.4, 1.0)
        glBegin(GL_TRIANGLES)
        glVertex2f(px + fx * step * 0.55, py + fy * step * 0.55)
        glVertex2f(px - fy * step * 0.30 - fx * step * 0.2,
                   py + fx * step * 0.30 - fy * step * 0.2)
        glVertex2f(px + fy * step * 0.30 - fx * step * 0.2,
                   py - fx * step * 0.30 - fy * step * 0.2)
        glEnd()

        glEnable(GL_TEXTURE_2D)
        gauge_text = tuple(int(c * 255) for c in gauge)
        draw_text(self.text, "MAP  %4.1fs" % left,
                  ox, top - 52, self.height, gauge_text)
        draw_text(self.text, "%d%%" % round(share * 100),
                  ox + size, top - 52, self.height, (150, 155, 168), right=True)
        draw_text(self.text, "visited %d of %d cells"
                  % (len(self.visited), self.grid * self.grid),
                  ox, top + size + 16, self.height, (190, 195, 205))
        self.end_hud()


def init_gl(width, height):
    glEnable(GL_DEPTH_TEST)
    glDisable(GL_CULL_FACE)
    glShadeModel(GL_SMOOTH)
    glClearColor(*FOG_COLOR)

    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.04, 0.04, 0.05, 1))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.05, 0.98, 0.88, 1))
    glLightfv(GL_LIGHT0, GL_SPECULAR, (0.2, 0.2, 0.2, 1))
    glLightf(GL_LIGHT0, GL_CONSTANT_ATTENUATION, 0.55)
    glLightf(GL_LIGHT0, GL_LINEAR_ATTENUATION, 0.10)
    glLightf(GL_LIGHT0, GL_QUADRATIC_ATTENUATION, 0.014)
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (0.042, 0.042, 0.058, 1))

    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE)

    glEnable(GL_FOG)
    glFogi(GL_FOG_MODE, GL_EXP2)
    glFogfv(GL_FOG_COLOR, FOG_COLOR)
    glFogf(GL_FOG_DENSITY, FOG_NORMAL)
    glHint(GL_FOG_HINT, GL_NICEST)

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(FOV, width / float(height), 0.08, 400.0)
    glMatrixMode(GL_MODELVIEW)


def capture(on):
    if not on:
        if hasattr(pygame.mouse, "set_relative_mode"):
            try:
                pygame.mouse.set_relative_mode(False)
            except (pygame.error, AttributeError):
                pass
        pygame.event.set_grab(False)
        pygame.mouse.set_visible(True)
        return False

    for _ in range(20):
        pygame.event.set_grab(True)
        if pygame.event.get_grab():
            break
        pygame.event.pump()
        pygame.time.wait(10)

    pygame.mouse.set_visible(False)

    active = False
    if hasattr(pygame.mouse, "set_relative_mode"):
        try:
            pygame.mouse.set_relative_mode(True)
            active = pygame.mouse.get_relative_mode()
        except (pygame.error, AttributeError):
            active = False

    pygame.mouse.get_rel()
    return active


def main():
    pygame.init()
    pygame.font.init()
    size = (1280, 800)
    pygame.display.set_mode(size, DOUBLEBUF | OPENGL)
    pygame.display.set_caption("COSC 4370 HW5 - The Vault - by Chase Brock")

    init_gl(*size)
    game = Game(size)
    relative = capture(True)

    print("The Vault - a %dx%d random maze." % (game.grid, game.grid))
    print("Reach the green portal in the far corner, but beware of the traps!")
    if not relative:
        print("relative mouse mode is unavailable, sorry if there are any issues with mouse controls!")

    centre = (size[0] // 2, size[1] // 2)

    clock = pygame.time.Clock()
    showing_map = False
    running = True
    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)

        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == MOUSEMOTION and game.captured:
                if relative or event.pos != centre:
                    game.look(*event.rel)
            elif event.type == MOUSEBUTTONDOWN and not game.captured:
                game.captured = True
                relative = capture(True)
            elif event.type == WINDOWFOCUSLOST and game.captured:
                game.captured = False
                capture(False)
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    if game.captured:
                        game.captured = False
                        capture(False)
                    else:
                        running = False
                elif event.key == K_r:
                    game.restart()
                elif event.key == K_n:
                    game.new_maze()
                elif event.key == K_TAB and game.map_left <= 0.0:
                    game.say("THE MAP IS SPENT", (200, 120, 120))
                elif event.key == K_h:
                    game.use_arrow()
                elif event.key == K_f:
                    game.drop_flare()
                elif event.key == K_SPACE:
                    game.start_survey()
                elif event.key == K_F1:
                    game.show_legend = not game.show_legend
                elif event.key in (K_LEFTBRACKET, K_MINUS):
                    game.grid = max(GRID_MIN, game.grid - 1)
                    game.new_maze()
                elif event.key in (K_RIGHTBRACKET, K_EQUALS):
                    game.grid = min(GRID_MAX, game.grid + 1)
                    game.new_maze()

        if game.captured and not pygame.event.get_grab():
            relative = capture(True)

        if game.captured and not relative:
            pygame.mouse.set_pos(centre)

        keys = pygame.key.get_pressed()
        showing_map = keys[K_TAB] and game.map_left > 0.0
        game.map_open = showing_map
        if showing_map and game.state == "play":
            game.map_left = max(0.0, game.map_left - dt)
        if game.captured:
            game.update(dt, keys)

        game.render_world()
        game.render_hud()
        if showing_map:
            game.render_map()
        pygame.display.flip()

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
