"""Live 3D viewport (OpenGL via PySide6) for a built face folder, reshaped by sliders.

Loads the same scene as portrait.py (skin opaque, hair/shells alpha), uploads it once, and on
every slider change moves the vertices by LiveShaper's displacement relative to the sliders
the folder was built with. Drag to orbit, wheel to zoom, double-click to reset the view.

Sculpt (set_sculpt_brush): left drag under a round brush, most in the middle, fading to the edge; only the
front-most layer under the brush (within 3 cm of it; skin: only what faces the camera). Brushes: grab (moves the
points with the cursor, Blender's Grab), draw (pushes the area out along its mean normal, Blender's Draw; Shift: in),
smooth (evens out kinks), inflate (pushes out along each point's normal; Shift: in). Mirror: the same on the other
side of the head. Target: the head's skin, hair, 3D beard / moustache, or hair and beard. The points it can move are
drawn. Offsets are kept per mesh ('hair_high.fmdl:<index>' -> (N, 3) m) on top of the build; the build's own
(sculptbuilt) are subtracted, like the sliders it was built with. What a head stroke moves carries over to everything
on the skin (hair, beard, eyeballs, head shell): each of their points takes the offset of the nearest skin point.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QMatrix4x4, QVector2D, QVector3D, QVector4D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture
from PySide6.QtOpenGLWidgets import QOpenGLWidget
import hairshape
import portrait
import shape
import texproj

GL_LINES, GL_TRIANGLES, GL_FLOAT = 0x0001, 0x0004, 0x1406
GL_ONE, GL_DEPTH_TEST, GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA = 1, 0x0B71, 0x0BE2, 0x0302, 0x0303
GL_SCISSOR_TEST = 0x0C11
GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT = 0x4000, 0x0100
GL_TEXTURE0 = 0x84C0

WIRE_VERT = """
attribute vec3 pos;
uniform mat4 mvp;
void main() {
    vec4 p = mvp * vec4(pos, 1.0);
    p.z -= 0.0008 * p.w;  // tiny camera-space bias prevents z-fighting over the solid surface
    gl_Position = p;
}
"""
WIRE_FRAG = """
uniform vec4 wireCol;
void main() { gl_FragColor = wireCol; }
"""

VERT = """
attribute vec3 pos; attribute vec3 nrm; attribute vec4 tan; attribute vec2 uv;
uniform mat4 mvp; uniform mat4 mv;
varying vec3 vn; varying vec3 vt; varying vec3 vb; varying vec3 vpos; varying vec2 vuv;
void main() {
    gl_Position = mvp * vec4(pos, 1.0);
    vpos = (mv * vec4(pos, 1.0)).xyz;
    vn = normalize((mv * vec4(nrm, 0.0)).xyz);
    vt = normalize((mv * vec4(tan.xyz, 0.0)).xyz);
    vb = cross(vn, vt) * tan.w;
    vuv = uv;
}
"""
FRAG = """
uniform sampler2D tex; uniform float pass_;   // 0 opaque, 1 hair alpha-test, 2 hair soft edges
uniform float skinTex;                        // 1 = face_bsm_alp (live color adjust active)
uniform sampler2D hairW;                      // face_bsm_alp hair weight per part: r scalp, g brows, b beard (texproj.region_weights)
uniform sampler2D nrmTex; uniform float hasNrm; uniform float nrmIsAG;
uniform sampler2D srmTex; uniform float hasSrm;
uniform float hairTex;                        // 1 = hair strand texture: recolor everything with h0
uniform float splitTex;                       // 1 = atlas split by fit.split_atlas: right half takes h4 (3D beard)
uniform vec4 adj;                             // brightness, contrast, saturation, warmth (texproj.adjust)
// color sets (texproj.hair_color): brightness, saturation, hue + contrast, grey;
// h0 strands of this draw (hair or 3D beard set), h1 painted scalp hair, h2 brows, h3 painted beard, h4 3D beard
uniform vec3 h0; uniform vec2 h0b; uniform vec3 h1; uniform vec2 h1b;
uniform vec3 h2; uniform vec2 h2b; uniform vec3 h3; uniform vec2 h3b;
uniform vec3 h4; uniform vec2 h4b;
uniform vec4 h0d; uniform vec4 h1d; uniform vec4 h2d; uniform vec4 h3d; uniform vec4 h4d;   // dye rgb 0..1, amount 0..1
uniform vec4 hOmbre; uniform float hOmbreSplit; // Two-Tone / Ombre tip rgb 0..1, amount 0..1, split 0..1
uniform float lightMode;                      // 0 = Studio, 1 = Day Stadium (Siang), 2 = Night Floodlight (Malam)
varying vec3 vn; varying vec3 vt; varying vec3 vb; varying vec3 vpos; varying vec2 vuv;
vec3 hairc(vec3 c, vec3 hadj, vec2 hadj2, vec4 dye) {
    float l0 = dot(clamp(c, 0.0, 1.0), vec3(0.299, 0.587, 0.114));
    c = c + (dye.rgb * pow(clamp(l0 / 0.25, 0.0, 1.6), 0.8) - c) * dye.a;   // dye first, the sliders work on it
    vec3 a = c * (1.0 + hadj.x / 100.0);
    float t = radians(hadj.z), cs = cos(t), sn = sin(t), k = 0.57735027, th = (1.0 - cs) / 3.0;
    a = mat3(cs + th, th + k * sn, th - k * sn,  th - k * sn, cs + th, th + k * sn,
             th + k * sn, th - k * sn, cs + th) * a;
    float luma = dot(a, vec3(0.299, 0.587, 0.114));
    a = vec3(luma) + (a - vec3(luma)) * (1.0 + hadj.y / 100.0);
    a = (a - 0.3) * (1.0 + hadj2.x / 100.0) + 0.3;
    float l2 = dot(clamp(a, 0.0, 1.0), vec3(0.299, 0.587, 0.114));
    a = a + (vec3(0.45 + 0.6 * l2) - a) * (hadj2.y / 100.0);
    return clamp(a, 0.0, 1.0);
}
void main() {
    vec4 c = texture2D(tex, vuv);
    if (skinTex > 0.5) {
        vec3 a = c.rgb + adj.x / 255.0;
        a = (a - 0.5) * (1.0 + adj.y / 100.0) + 0.5;
        float luma = dot(a, vec3(0.299, 0.587, 0.114));
        a = vec3(luma) + (a - vec3(luma)) * (1.0 + adj.z / 100.0);
        a.r += adj.w / 255.0; a.b -= adj.w / 255.0;
        vec3 w = texture2D(hairW, vuv).rgb;
        vec3 o = c.rgb;
        c.rgb = o + (clamp(a, 0.0, 1.0) - o) * (1.0 - (w.r + w.g + w.b)) + (hairc(o, h1, h1b, h1d) - o) * w.r
                  + (hairc(o, h2, h2b, h2d) - o) * w.g + (hairc(o, h3, h3b, h3d) - o) * w.b;
    } else if (hairTex > 0.5) {
        bool isBeardSplit = (splitTex > 0.5 && vuv.x >= 0.5);
        vec3 hc = isBeardSplit ? hairc(c.rgb, h4, h4b, h4d) : hairc(c.rgb, h0, h0b, h0d);
        if (!isBeardSplit && hOmbre.a > 0.001) {
            float vv = fract(vuv.y);
            float wt = smoothstep(max(0.0, hOmbreSplit - 0.22), min(1.0, hOmbreSplit + 0.22), vv) * hOmbre.a;
            float lm = dot(clamp(hc, 0.0, 1.0), vec3(0.299, 0.587, 0.114));
            vec3 tip = hOmbre.rgb * pow(clamp(lm / 0.28, 0.0, 1.6), 0.78);
            hc = clamp(mix(hc, tip, wt), 0.0, 1.0);
        }
        c.rgb = hc;
    }
    vec3 N = normalize(vn);
    vec3 V = normalize(-vpos);
    // Calibrated Fox Engine lighting presets: 0 = Studio, 1 = Day Stadium (overhead sun), 2 = Night Floodlight
    vec3 L1 = normalize(vec3(0.35, 0.45, 1.0));
    vec3 L2 = normalize(vec3(-0.55, 0.25, 0.65));
    vec3 col1 = vec3(1.00, 0.99, 0.98);
    vec3 col2 = vec3(0.92, 0.96, 1.02);
    vec3 ambCol = vec3(0.48, 0.48, 0.49);
    vec3 bounce = vec3(0.0);
    float k1 = 0.54, k2 = 0.14, specScale = 1.0, spec2Scale = 0.0, rimAmt = 0.04;
    vec3 rimCol = vec3(0.95, 0.97, 1.0);
    if (lightMode > 0.5 && lightMode < 1.5) {
        // Day Stadium (Siang): steep afternoon sun + cool sky fill + subtle green pitch bounce
        L1 = normalize(vec3(0.28, 0.84, 0.66));
        L2 = normalize(vec3(-0.48, 0.52, 0.62));
        col1 = vec3(1.06, 1.02, 0.95);
        col2 = vec3(0.84, 0.93, 1.06);
        ambCol = vec3(0.44, 0.46, 0.50);
        k1 = 0.62; k2 = 0.22; specScale = 1.18; spec2Scale = 0.18; rimAmt = 0.07;
        rimCol = vec3(0.92, 0.97, 1.06);
    } else if (lightMode >= 1.5) {
        // Night Stadium (Malam): dual elevated halogen floodlights + cool night ambient + glossy sweat highlights
        L1 = normalize(vec3(0.58, 0.68, 0.72));
        L2 = normalize(vec3(-0.62, 0.56, 0.58));
        col1 = vec3(0.97, 1.00, 1.07);
        col2 = vec3(0.86, 0.93, 1.06);
        ambCol = vec3(0.32, 0.35, 0.42);
        k1 = 0.64; k2 = 0.34; specScale = 1.60; spec2Scale = 0.62; rimAmt = 0.20;
        rimCol = vec3(0.84, 0.93, 1.08);
    }
    vec3 rgb;
    if (hasNrm > 0.5) {
        vec4 nm = texture2D(nrmTex, vuv);
        vec2 nxy = ((nrmIsAG > 0.5) ? vec2(nm.a, nm.g) : vec2(nm.r, nm.g)) * 2.0 - 1.0;
        nxy *= 0.85;
        float nz = sqrt(max(0.0, 1.0 - clamp(dot(nxy, nxy), 0.0, 0.99)));
        vec3 T = normalize(vt - N * dot(N, vt));
        vec3 B = normalize(vb);
        vec3 Np = normalize(T * nxy.x + B * nxy.y + N * nz);
        float d1 = clamp((dot(Np, L1) + 0.30) / 1.30, 0.0, 1.0);
        float d2 = clamp((dot(Np, L2) + 0.20) / 1.20, 0.0, 1.0);
        if (lightMode > 0.5 && lightMode < 1.5) {
            bounce = clamp(-Np.y, 0.0, 1.0) * vec3(0.06, 0.08, 0.05);
        }
        vec3 diff = ambCol + col1 * (k1 * d1) + col2 * (k2 * d2) + bounce;
        vec3 specRgb = vec3(0.0);
        if (hasSrm > 0.5) {
            vec3 srm = texture2D(srmTex, vuv).rgb;
            float rough = clamp(srm.g, 0.28, 0.98);
            float gloss = 1.0 - rough;
            float shin = exp2(6.5 * gloss + 1.5);
            vec3 H1 = normalize(L1 + V);
            float sp1 = pow(max(dot(Np, H1), 0.0), shin);
            float baseSpec = srm.r * (0.04 + 0.34 * gloss * gloss);
            specRgb += col1 * (sp1 * baseSpec * specScale);
            if (spec2Scale > 0.01) {
                vec3 H2 = normalize(L2 + V);
                float sp2 = pow(max(dot(Np, H2), 0.0), shin);
                specRgb += col2 * (sp2 * baseSpec * spec2Scale);
            }
        }
        float fres = pow(1.0 - clamp(dot(Np, V), 0.0, 1.0), 3.2);
        vec3 rim = rimCol * (fres * rimAmt * (0.4 + 0.6 * max(Np.y, 0.0)));
        rgb = clamp(c.rgb * diff + specRgb + rim, 0.0, 1.0);
    } else {
        float d1 = abs(dot(N, L1));
        float d2 = abs(dot(N, L2));
        vec3 diff = (ambCol + vec3(0.07)) + col1 * (k1 * 1.05 * d1) + col2 * (k2 * 0.85 * d2);
        float fres = pow(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 3.0);
        rgb = clamp(c.rgb * diff + rimCol * (fres * rimAmt * 0.5), 0.0, 1.0);
    }
    if (pass_ < 0.5) { gl_FragColor = vec4(rgb, 1.0); return; }
    if (pass_ < 1.5) { if (c.a < 0.5) discard; gl_FragColor = vec4(rgb, 1.0); return; }
    if (c.a >= 0.5 || c.a < 0.04) discard;
    gl_FragColor = vec4(rgb, c.a);
}
"""


def normals(v, t):
    n = np.zeros_like(v)
    fn = np.cross(v[t[:, 2]] - v[t[:, 0]], v[t[:, 1]] - v[t[:, 0]])  # FMDL winds clockwise
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)).astype(np.float32)


def tangents(v, uv, t, n):
    """Per-vertex (N, 4) float32 tangent (tx, ty, tz, handedness) for live tangent-space normal mapping."""
    v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    u0, u1, u2 = uv[t[:, 0]], uv[t[:, 1]], uv[t[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    du1, du2 = u1 - u0, u2 - u0
    det = du1[:, 0] * du2[:, 1] - du2[:, 0] * du1[:, 1]
    inv = np.where(np.abs(det) > 1e-12, 1.0 / np.where(np.abs(det) > 1e-12, det, 1.0), 0.0)[:, None]
    ft = (e1 * du2[:, 1:2] - e2 * du1[:, 1:2]) * inv
    fb = (e2 * du1[:, 0:1] - e1 * du2[:, 0:1]) * inv
    tan = np.zeros_like(v, dtype=np.float32)
    bit = np.zeros_like(v, dtype=np.float32)
    for k in range(3):
        np.add.at(tan, t[:, k], ft)
        np.add.at(bit, t[:, k], fb)
    # Gram-Schmidt orthogonalize against vertex normal & compute handedness
    tan = tan - n * (n * tan).sum(1, keepdims=True)
    tl = np.linalg.norm(tan, axis=1, keepdims=True)
    fallback = np.where(np.abs(n[:, 0:1]) < 0.9, np.array([1.0, 0.0, 0.0], np.float32), np.array([0.0, 1.0, 0.0], np.float32))
    tan = np.where(tl > 1e-8, tan / np.maximum(tl, 1e-8), fallback)
    w = np.where((np.cross(n, tan) * bit).sum(1) < 0.0, -1.0, 1.0).astype(np.float32)[:, None]
    return np.hstack([tan.astype(np.float32), w])


def pick(parts, mvp, size, x, y):
    """The opaque surface under widget pixel (x, y): (texture name, u, v) of the front-most triangle there,
    or None. mvp: 4x4 numpy (world -> clip), size: (width, height) of the widget. Parts use their 'cur'
    vertices (as drawn) when set."""
    w, h = size
    best = None
    for p in parts:
        if not p.get('opaque'):
            continue
        v = np.asarray(p.get('cur', p['v']), np.float64)
        c = np.hstack([v, np.ones((len(v), 1))]) @ mvp.T
        ok = c[:, 3] > 1e-6
        ndc = c[:, :3] / np.where(ok, c[:, 3], 1)[:, None]
        sx, sy, z = (ndc[:, 0] + 1) / 2 * w, (1 - ndc[:, 1]) / 2 * h, ndc[:, 2]
        t = p['t']
        ax, bx, cx = sx[t[:, 0]], sx[t[:, 1]], sx[t[:, 2]]
        ay, by, cy = sy[t[:, 0]], sy[t[:, 1]], sy[t[:, 2]]
        near = ok[t].all(1) & (np.minimum(np.minimum(ax, bx), cx) <= x) & (np.maximum(np.maximum(ax, bx), cx) >= x) \
            & (np.minimum(np.minimum(ay, by), cy) <= y) & (np.maximum(np.maximum(ay, by), cy) >= y)
        for k in np.nonzero(near)[0]:
            det = (by[k] - cy[k]) * (ax[k] - cx[k]) + (cx[k] - bx[k]) * (ay[k] - cy[k])
            if abs(det) < 1e-12:
                continue
            l1 = ((by[k] - cy[k]) * (x - cx[k]) + (cx[k] - bx[k]) * (y - cy[k])) / det
            l2 = ((cy[k] - ay[k]) * (x - cx[k]) + (ax[k] - cx[k]) * (y - cy[k])) / det
            l3 = 1 - l1 - l2
            if min(l1, l2, l3) < -1e-6:
                continue
            a, b, cc = t[k]
            depth = l1 * z[a] + l2 * z[b] + l3 * z[cc]
            if best is None or depth < best[0]:
                uv = l1 * p['uv'][a] + l2 * p['uv'][b] + l3 * p['uv'][cc]
                best = (depth, p['tex_name'], float(uv[0] % 1), float(uv[1] % 1))
    return None if best is None else best[1:]


class Viewport(QOpenGLWidget):
    picked = Signal(str, float, float)  # a click (no drag) on the model: texture name, u, v (tattoo placing)
    sculpted = Signal()                  # a sculpt stroke finished (offsets changed)
    hovered = Signal(str, float, float)  # with hover_pick on: the point under the resting cursor ('' = none)
    radius_step = Signal(int)            # [ / ] keyboard brush resize delta
    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 420)
        self.parts, self.gpu, self.shaper = [], [], None
        self.yaw, self.pitch, self.dist = 0.0, 0.0, 0.62
        self.center = QVector3D(0, 1.62, 0.05)
        self.last = None
        self.pending = None  # scene loaded before GL was ready
        self.adj = (0.0, 0.0, 0.0, 0.0)
        self.cols = {p: ((0.0, 0.0, 0.0), (0.0, 0.0), (0.0, 0.0, 0.0, 0.0)) for p in texproj.PARTS}  # texproj color sets
        self.ombre = (0.85, 0.66, 0.35, 0.0)
        self.ombre_split = 0.50
        self.orig_adj = (0.0, 0.0, 0.0, 0.0)
        self.orig_cols = {p: ((0.0, 0.0, 0.0), (0.0, 0.0), (0.0, 0.0, 0.0, 0.0)) for p in texproj.PARTS}
        self.orig_ombre = (0.85, 0.66, 0.35, 0.0)
        self.orig_ombre_split = 0.50
        self.before_after = False    # Live split-screen wipe: left = baseline build, right = live edits!
        self.split_x = 0.50
        self._drag_split = False
        self.hair_params = None
        self.mode, self.photo_alpha = 'free', 0.5  # free 3D | overlay (photo on top) | side by side
        self.photo, self.cam = None, None
        self.cams, self.cam_idx = [], 0   # [(camera (M, toward), QImage)]: the main photo, then side photos
        self.new_skin = None  # texture waiting for upload (set_skin_texture before GL init)
        self.new_tex = {}     # hair strand textures waiting for upload (set_texture), by ftex name
        self.roll, self.pan_x, self.pan_y = 0.0, 0.0, 0.0  # middle drag turns freely, right drag pans
        self.hover_pick = False  # tattoo tool: report the point under the cursor (hovered) for a preview
        from PySide6.QtCore import QTimer
        self._hover_timer = QTimer(self, singleShot=True, interval=40)
        self._hover_timer.timeout.connect(self._hover_now)
        self._hover_pos = None
        self.setMouseTracking(True)
        self.brush = None  # sculpt brush {'radius', 'strength', 'mode', 'mirror', 'target', 'points', 'front_only', 'wireframe'}
        self.show_wireframe = False  # Blender-style mesh wireframe overlay toggle (works in Orbit & Sculpt!)
        self.light_mode = 'studio'   # 'studio' | 'day' | 'night' (calibrated PES 2021 Fox Engine stadium presets)
        self.setFocusPolicy(Qt.ClickFocus)  # Ctrl+Z after a stroke
        self.sculpt, self.sculpt_built, self.sculpt_undo, self.sculpt_redo = {}, {}, [], []
        self._follow_map = None   # head sculpt: per non-skin part, its points' nearest skin point (_follow)
        self._sliders, self._cursor, self._grab = {}, None, None

    def set_lighting(self, mode):
        """Switch Fox Engine PBR stadium lighting preset: 'studio' | 'day' | 'night'."""
        m = str(mode or 'studio').lower()
        self.light_mode = m if m in ('studio', 'day', 'night') else 'studio'
        self.update()

    def set_before_after(self, on, reset_split=False):
        """Toggle live Before/After 3D split-screen wipe (left = built baseline, right = current edits)."""
        self.before_after = bool(on)
        if reset_split:
            self.split_x = 0.50
        self._drag_split = False
        if not self.before_after and not self.brush:
            self.setCursor(Qt.ArrowCursor)
        self.update()

    @staticmethod
    def _parse_color_opts(opts):
        o = opts or {}
        adj = tuple(float(o.get(k, 0)) for k in ('brightness', 'contrast', 'saturation', 'warmth'))
        def dye(p):
            rgb = int(o.get(f'{p}_dye', 0))
            return (((rgb >> 16) & 255) / 255, ((rgb >> 8) & 255) / 255, (rgb & 255) / 255,
                    float(o.get(f'{p}_dye_amount', 0)) / 100)
        cols = {p: (tuple(float(o.get(f'{p}_{k}', 0)) for k in ('bright', 'sat', 'hue')),
                    tuple(float(o.get(f'{p}_{k}', 0)) for k in ('contrast', 'grey')), dye(p))
                for p in texproj.PARTS}
        oc = int(o.get('hair_ombre_color', texproj.DEFAULTS['hair_ombre_color']))
        ombre = (((oc >> 16) & 255) / 255.0, ((oc >> 8) & 255) / 255.0, (oc & 255) / 255.0,
                 float(o.get('hair_ombre_amount', 0)) / 100.0)
        osplit = float(np.clip(o.get('hair_ombre_split', 50), 15, 85)) / 100.0
        return adj, cols, ombre, osplit

    def set_baseline_color(self, opts):
        """Capture baseline color state (for Before side of Before/After split-screen)."""
        self.orig_adj, self.orig_cols, self.orig_ombre, self.orig_ombre_split = self._parse_color_opts(opts)
        if self.before_after:
            self.update()

    def set_wireframe(self, on):
        """Toggle Blender-style wireframe mesh overlay (GL_LINES) in 3D view."""
        self.show_wireframe = bool(on)
        self.update()

    def set_camera_view(self, preset):
        """Snap 3D viewport camera to standard Blender ortho-style viewing angles."""
        presets = {'front': (0.0, 0.0), 'three_quarter': (-32.0, 4.0), 'left': (90.0, 0.0),
                   'right': (-90.0, 0.0), 'back': (180.0, 0.0)}
        if preset in presets:
            self.yaw, self.pitch = presets[preset]
            self.roll = self.pan_x = self.pan_y = 0.0
            self.dist = getattr(self, 'home_dist', 0.62)
            self.update()

    # ---- scene ------------------------------------------------------------------------
    def load(self, face_dir, cache_path, texraw=None, hairraw_prefix=None):
        """Load a built face folder and its fitcache npz (from fit.py). texraw: face_bsm before
        the color corrections; hairraw_prefix + <name>.png: strand textures before the hair
        recolor; so set_color() can preview both live without applying them twice."""
        parts = portrait.load_scene(face_dir)
        raws = {}
        if texraw and Path(texraw).exists():
            raws['face_bsm_alp.ftex'] = texraw
        for p in parts:
            if hairraw_prefix and hairshape.is_hair(p['material'], p['tex_name']) and p['tex_name'] != 'face_bsm_alp.ftex':
                f = Path(f'{hairraw_prefix}{Path(p["tex_name"]).stem}.png')
                if f.exists():
                    raws[p['tex_name']] = f
        loaded = {name: np.asarray(Image.open(f).convert('RGBA')) for name, f in raws.items()}
        for p in parts:
            if p['tex_name'] in loaded:
                p['tex'] = loaded[p['tex_name']]
        skin = np.vstack([p['v'] for p in parts if p['material'].startswith('fox_skin_mat')
                          and not hairshape.skin_hair(p['material'], p['tex_name'])])
        self.hair_params = hairshape.head_params(skin)
        cache = dict(np.load(cache_path))
        self.built_with = json.loads(str(cache.pop('sliders')))
        if 'tex_opts' in cache:
            try:
                self.set_baseline_color(json.loads(str(cache['tex_opts'])))
            except Exception:  # noqa: BLE001
                pass
        self.final_tex = set()
        self.masks = texproj.load_masks(cache)   # a build from before ear_mask: the ears from its base
        for k in texproj.MASKS:
            cache.pop(k, None)
        self.split = {f'{n}.ftex' for n in cache.pop('beard_split', np.array([])).tolist()}
        bk = {k: cache.pop(k) for k in ('beard_kind', 'beard_out', 'beard_w', 'beard_off') if k in cache}
        for p in parts:  # 3D moustache / beard vertices (fit.post_hair): their own sliders
            if len(bk) == 4 and p.get('fmdl') == 'hair_high.fmdl' and p['index'] + 1 < len(bk['beard_off']):
                a, b = bk['beard_off'][p['index']], bk['beard_off'][p['index'] + 1]
                if b - a == len(p['v']) and bk['beard_kind'][a:b].any():
                    p['beard'] = (bk['beard_kind'][a:b], bk['beard_out'][a:b], bk['beard_w'][a:b])
        photo = str(cache.pop('photo', ''))
        self.cams = []
        if 'cam_M' in cache:
            self.cams.append(((cache.pop('cam_M'), cache.pop('cam_dir')), photo))
        if 'side_M' in cache:
            files = json.loads(str(cache.pop('side_photo')))
            self.cams += [((M, d), f) for M, d, f in zip(cache.pop('side_M'), cache.pop('side_dir'), files)]
        self.cams = [(c, QImage(f) if f and Path(f).exists() else None) for c, f in self.cams]
        self._pick_cam()
        pts = np.vstack([p['v'] for p in parts])
        self.shaper = shape.LiveShaper(cache, pts, self.built_with)
        self.base_disp = self.shaper.displacement(self.built_with)
        self.parts = parts
        # skin seams (face_high's pieces, hair_high's back of the head): normals welded there, as in the files
        self._seams = {id(parts[i]): [(a, parts[j], b) for a, j, b in links]
                       for i, links in portrait.skin_seams(parts).items()}
        self._follow_map = None
        # Load face_nrm & face_srm for live Fox-Engine-style PBR micro-pore & specular preview!
        import ftex
        self.nrm_rgba, self.srm_rgba, self.nrm_is_ag = None, None, False
        si = Path(face_dir) / 'sourceimages' / '#windx11'
        for attr, fn in (('nrm_rgba', 'face_nrm.ftex'), ('srm_rgba', 'face_srm.ftex')):
            fp = si / fn
            if fp.exists():
                try:
                    setattr(self, attr, np.asarray(ftex.to_image(fp.read_bytes()).convert('RGBA')))
                except Exception:  # noqa: BLE001
                    pass
        if self.nrm_rgba is not None:
            self.nrm_is_ag = (texproj.nrm_channels(self.nrm_rgba)[0] == 3)
        # Keep clean pre-aging copies of face_bsm_alp & face_nrm for live Tab 03 Aging/Wrinkles 3D PBR preview!
        self._raw_skin_rgba = next((p['tex'].copy() for p in parts if p['tex_name'] == 'face_bsm_alp.ftex'), None)
        self._raw_nrm_rgba = None
        if texraw:
            nr_p = Path(texraw).with_name(Path(texraw).name.replace('texraw_', 'nrmraw_'))
            if nr_p.exists():
                try:
                    self._raw_nrm_rgba = np.asarray(Image.open(nr_p).convert('RGBA'))
                except Exception:  # noqa: BLE001
                    self._raw_nrm_rgba = None
        if self._raw_nrm_rgba is None and self.nrm_rgba is not None:
            self._raw_nrm_rgba = self.nrm_rgba.copy()
        self._live_aging = self._live_ear = 0
        self._ear_skin = None
        self.new_nrm = None
        ag0, ec0 = int(getattr(self, '_pending_aging', 0)), int(getattr(self, '_pending_ear', 0))
        if (ag0 > 0 or ec0) and self._raw_skin_rgba is not None:
            self.new_skin = self._live_skin(ag0, ec0)
            if ag0 > 0 and self._raw_nrm_rgba is not None:
                import aging
                self.new_nrm = aging.apply_normal(self._raw_nrm_rgba, ag0, tex_rgba=self._raw_skin_rgba, masks=self.masks)
            self._live_aging, self._live_ear = ag0, ec0
        skin = np.vstack([p['v'] for p in parts if p['opaque']])
        c = (skin.min(0) + skin.max(0)) / 2
        self.center = QVector3D(float(c[0]), float(skin[:, 1].max() - 0.12), float(c[2]))
        if self.isValid():
            self.makeCurrent()
            self._upload()
            self.doneCurrent()
        else:
            self.pending = True
        self.update()

    def load_parts(self, parts, center, dist):
        """Show given meshes instead of a face folder (arm / thigh preview): dicts with v, uv, t, tex,
        tex_name. No sliders, colors or photo comparison."""
        self.parts = [dict(p, material='fox_skin_mat', opaque=True) for p in parts]
        self._follow_map = None
        self.nrm_rgba, self.srm_rgba, self.nrm_is_ag = None, None, False
        self.shaper, self.cam, self.photo, self.masks, self.split, self.final_tex = None, None, None, {}, set(), set()
        self.cams = []
        self.center, self.dist, self.yaw, self.pitch = QVector3D(*center), dist, 0.0, 0.0
        self.home_dist, self.fit_dist, self.user_zoom = dist, dist, False
        self._fit_aspect()
        if self.isValid():
            self.makeCurrent()
            self._upload()
            self.doneCurrent()
        else:
            self.pending = True
        self.update()

    def _fit_aspect(self):
        """Wide models (arms held out) in a narrow view: back the camera off so they fit across too."""
        if getattr(self, 'fit_dist', None) and not getattr(self, 'user_zoom', False):
            self.dist = self.home_dist = self.fit_dist / min(1.0, self.width() / max(self.height(), 1))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_aspect()

    def set_compare(self, mode, photo_alpha=None, cam_idx=None):
        """'free' (orbit), 'overlay' (photo over the model, both through the photo's camera) or
        'side' (photo | model through the photo's camera). cam_idx: 0 = the main photo, 1.. = the side photos."""
        self.mode = mode
        if photo_alpha is not None:
            self.photo_alpha = photo_alpha
        if cam_idx is not None:
            self.cam_idx = cam_idx
            self._pick_cam()
        self.update()

    def _pick_cam(self):
        cam, img = self.cams[self.cam_idx] if self.cam_idx < len(self.cams) else (None, None)
        self.cam, self.photo = cam, img

    def can_compare(self):
        return self.cam is not None and self.photo is not None and not self.photo.isNull()

    def set_skin_texture(self, rgba, final=False):
        """Replace face_bsm_alp on the GPU (texture editor strokes).
        final=True: skin/scalp color adjustments already applied (so shader does not double-apply)."""
        self.new_skin = np.ascontiguousarray(rgba)
        self.final_tex = getattr(self, 'final_tex', set()) - {'face_bsm_alp.ftex'} | ({'face_bsm_alp.ftex'} if final else set())
        if self.isValid() and self.gpu:
            self.makeCurrent()
            self._upload_skin()
            self.doneCurrent()
        self.update()

    def set_texture(self, tex_name, rgba, final=False):
        """Replace one texture on the GPU by its ftex name (texture editor: face or hair strands).
        final: colors already applied (texproj.adjust / texedit.final_hair): the shader leaves it as it is."""
        if tex_name == 'face_bsm_alp.ftex':
            return self.set_skin_texture(rgba, final=final)
        self.new_tex[tex_name] = np.ascontiguousarray(rgba)
        self.final_tex = getattr(self, 'final_tex', set()) - {tex_name} | ({tex_name} if final else set())
        if self.isValid() and self.gpu:
            self.makeCurrent()
            self._upload_textures()
            self.doneCurrent()
        self.update()

    def _upload_textures(self):
        for name, rgba in self.new_tex.items():
            tex = self._make_texture(rgba)
            for g in self.gpu:
                if g['name'] == name:
                    g['tex'] = tex
            self.part_tex[name] = tex  # keep a reference
        self.new_tex = {}

    def _upload_hair_weight(self, rgba):
        r = texproj.region_weights(rgba, getattr(self, 'masks', {}))
        w = [(r[k] * 255 + 0.5).astype(np.uint8) for k in ('scalp', 'brow', 'beard')]
        self.hair_w_tex = self._make_texture(np.dstack(w + [np.full_like(w[0], 255)]))

    def _upload_skin(self):
        # texture-editor strokes keep the hair weight of the loaded texture (recomputing it per
        # stroke would lag; strokes rarely repaint hair)
        if self.new_skin is not None:
            tex = self._make_texture(self.new_skin)
            for g in self.gpu:
                if g['skin']:
                    g['tex'] = tex
            self.skin_tex = tex  # keep a reference
            self.new_skin = None
        if getattr(self, 'new_nrm', None) is not None:
            self.nrm_tex = self._make_texture(self.new_nrm)
            self.new_nrm = None

    @staticmethod
    def _make_texture(rgba):
        t = np.ascontiguousarray(rgba)
        img = QImage(t.data, t.shape[1], t.shape[0], 4 * t.shape[1], QImage.Format_RGBA8888).copy()
        tex = QOpenGLTexture(img)
        tex.setMinificationFilter(QOpenGLTexture.LinearMipMapLinear)
        tex.setMagnificationFilter(QOpenGLTexture.Linear)
        tex.setWrapMode(QOpenGLTexture.Repeat)
        return tex

    def _live_skin(self, ag, ec):
        """face_bsm_alp with what the shader cannot do (ear_clean, aging; texproj.adjust's order) on its clean copy."""
        masks = getattr(self, 'masks', None) or {}
        skin = self._raw_skin_rgba
        if ec and masks.get('ears') is not None:
            if getattr(self, '_ear_skin', None) is None:   # once per face: an aging slider drag reuses it
                self._ear_skin = texproj.clean_ears(skin, masks['ears'])
            skin = self._ear_skin
        if ag > 0:
            import aging
            skin = aging.apply_albedo(skin, ag, masks=masks)
        return skin

    def set_color(self, opts):
        """Live skin color correction + hair recolor + Two-Tone Ombre + live 3D PBR Aging/Wrinkles + ear cleaning."""
        self.adj, self.cols, self.ombre, self.ombre_split = self._parse_color_opts(opts)
        ag = int(np.clip((opts or {}).get('aging', 0), 0, 100))
        ec = int(bool((opts or {}).get('ear_clean', 0)))
        self._pending_aging, self._pending_ear = ag, ec
        new_ag = ag != getattr(self, '_live_aging', 0)
        if (new_ag or ec != getattr(self, '_live_ear', 0)) and getattr(self, '_raw_skin_rgba', None) is not None:
            if 'face_bsm_alp.ftex' not in getattr(self, 'final_tex', set()):
                self.new_skin = self._live_skin(ag, ec)
            if new_ag and getattr(self, '_raw_nrm_rgba', None) is not None:
                import aging
                self.new_nrm = aging.apply_normal(self._raw_nrm_rgba, ag, tex_rgba=self._raw_skin_rgba,
                                                  masks=getattr(self, 'masks', None))
            self._live_aging, self._live_ear = ag, ec
            if self.isValid() and self.gpu:
                self.makeCurrent()
                self._upload_skin()
                self.doneCurrent()
        self.update()

    @staticmethod
    def sculpt_key(p):
        return f"{p.get('fmdl', '')}:{p.get('index', -1)}"

    def _own_delta(self, p):
        """This part's own sculpt offsets relative to the build's (zeros when none / another mesh)."""
        n = len(p['v'])
        k = self.sculpt_key(p)
        d = np.zeros((n, 3), np.float32)
        for src, sign in ((self.sculpt, 1), (self.sculpt_built, -1)):
            a = src.get(k)
            if a is not None and len(a) == n:
                d += sign * a
        return d

    @staticmethod
    def is_skin(p):
        return bool(p['opaque']) and p['material'].startswith('fox_skin')

    def _head_sculpted(self):
        keys = {self.sculpt_key(p) for p in self.parts if self.is_skin(p)}
        return any(k in keys and np.abs(a).max() > 1e-7 for src in (self.sculpt, self.sculpt_built) for k, a in src.items())

    def _follow(self):
        """(skin part indices, {other part index: its points' nearest point in the stacked skin}), built once."""
        if self._follow_map is None:
            skin = [i for i, p in enumerate(self.parts) if self.is_skin(p)]
            S = np.vstack([self.parts[i]['v'] for i in skin]).astype(np.float32)
            ss = (S ** 2).sum(1)
            near = {}
            for i, p in enumerate(self.parts):
                if i in skin:
                    continue
                v = np.asarray(p['v'], np.float32)
                idx = np.empty(len(v), np.int64)
                for a in range(0, len(v), 2048):
                    c = v[a:a + 2048]
                    idx[a:a + 2048] = ((c ** 2).sum(1)[:, None] + ss[None] - 2 * c @ S.T).argmin(1)
                near[i] = idx
            self._follow_map = (skin, near)
        return self._follow_map

    def _sculpt_delta(self, p):
        """This part's sculpt offsets relative to the build's, with what the head sculpt carries over to it."""
        d = self._own_delta(p)
        if not self.is_skin(p) and self._head_sculpted():
            skin, near = self._follow()
            i = next((j for j, q in enumerate(self.parts) if q is p), None)
            if i in near:
                d = d + np.vstack([self._own_delta(self.parts[j]) for j in skin])[near[i]]
        return d

    def set_sculpt(self, offsets, built):
        """Sculpt offsets now and those baked into the build ({key: (N, 3)}); redraws."""
        self.sculpt = {k: np.asarray(v, np.float32).copy() for k, v in (offsets or {}).items()}
        self.sculpt_built = {k: np.asarray(v, np.float32) for k, v in (built or {}).items()}
        self.sculpt_undo = []
        self.set_sliders(self._sliders)

    def set_sculpt_brush(self, brush):
        self.brush = brush
        self.setCursor(Qt.CrossCursor if brush else Qt.ArrowCursor)
        self.update()

    def _snapshot(self):
        return {k: v.copy() for k, v in self.sculpt.items()}

    def undo_sculpt(self):
        if self.sculpt_undo:
            self.sculpt_redo.append(self._snapshot())
            self.sculpt = self.sculpt_undo.pop()
            self.set_sliders(self._sliders)
            self.sculpted.emit()

    def redo_sculpt(self):
        if self.sculpt_redo:
            self.sculpt_undo.append(self._snapshot())
            self.sculpt = self.sculpt_redo.pop()
            self.set_sliders(self._sliders)
            self.sculpted.emit()

    def clear_sculpt(self, target=None):
        """All sculpt offsets, or only those of what target (as the brush's) can move."""
        if not self.sculpt:
            return
        before = self._snapshot()
        if target is None:
            self.sculpt = {}
        else:
            brush, self.brush = self.brush, dict(self.brush or {}, target=target)
            for p in self.parts:
                a, m = self.sculpt.get(self.sculpt_key(p)), self._eligible(p)
                if a is not None and m is not None and len(a) == len(m):
                    a[m] = 0
            self.brush = brush
        self.sculpt_undo.append(before)
        self.sculpt_redo = []
        self.set_sliders(self._sliders)
        self.sculpted.emit()

    def _write(self, p, g):
        v = (p['nosc'] + self._sculpt_delta(p)).astype(np.float32)
        p['cur'] = v  # as drawn: picking (tattoo placing) hits what is on screen
        g['vbo'].bind()
        g['vbo'].write(0, self._interleave(v, p, self._normals(p, v)).tobytes(), g['size'])
        g['vbo'].release()
        if 'wire_vbo' in g and 'edges' in p:
            wdata = np.ascontiguousarray(v[p['edges']], dtype=np.float32).tobytes()
            g['wire_vbo'].bind()
            g['wire_vbo'].write(0, wdata, g['wire_size'])
            g['wire_vbo'].release()

    def set_sliders(self, sliders):
        """Face sliders (shape.py, relative to the build) and hair sliders (hairshape.py)."""
        self._sliders = dict(sliders or {})
        if self.shaper is None:
            return
        delta = self.shaper.displacement(sliders) - self.base_disp
        i = 0
        self.makeCurrent()
        for p, g in zip(self.parts, self.gpu):
            n = len(p['v'])
            v = p['v'] + delta[i:i + n]
            if hairshape.is_hair(p['material'], p['tex_name']):
                v = v + hairshape.displacement(p['v'], p['material'], sliders, self.hair_params, p['tex_name'], p.get('beard')) \
                      - hairshape.displacement(p['v'], p['material'], self.built_with, self.hair_params, p['tex_name'], p.get('beard'))
            p['nosc'] = v.astype(np.float32)  # before the sculpt offsets
            i += n
            self._write(p, g)
        self.doneCurrent()
        self.update()

    def _normals(self, p, v):
        """Vertex normals of part p at positions v, welded at the skin seams with the parts it meets (normals per
        part alone broke the light into a line behind the ears)."""
        n0 = normals(v, p['t'])
        links = (getattr(self, '_seams', None) or {}).get(id(p))
        if not links:
            return n0
        n = n0.copy()
        for a, q, b in links:   # q may be p itself: split for its UVs (the back midline)
            n[a] += n0[b] if q is p else normals(np.asarray(q.get('cur', q.get('nosc', q['v'])), np.float32), q['t'])[b]
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)

    @staticmethod
    def _interleave(v, p, n=None):
        """Un-indexed (3 vertices per triangle) pos/normal/tangent/uv: PySide6's glDrawElements rejects a
        buffer offset, so everything is drawn with glDrawArrays. n: the vertex normals (else per part)."""
        n = normals(v, p['t']) if n is None else n
        uv = p['uv'].astype(np.float32)
        tan = tangents(v, uv, p['t'], n)
        data = np.hstack([v, n, tan, uv]).astype(np.float32)
        return data[p['t'].ravel()]

    def _upload(self):
        textures = {}
        self.gpu = []
        self.hair_w_tex = None
        self.nrm_tex = self._make_texture(self.nrm_rgba) if getattr(self, 'nrm_rgba', None) is not None else None
        self.srm_tex = self._make_texture(self.srm_rgba) if getattr(self, 'srm_rgba', None) is not None else None
        for p in self.parts:
            if self.hair_w_tex is None and p['tex_name'] == 'face_bsm_alp.ftex':
                self._upload_hair_weight(p['tex'])
            key = id(p['tex'])
            if key not in textures:
                textures[key] = self._make_texture(p['tex'])
            data = self._interleave(p['v'].astype(np.float32), p, self._normals(p, p['v'].astype(np.float32))).tobytes()
            vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
            vbo.create(); vbo.setUsagePattern(QOpenGLBuffer.DynamicDraw); vbo.bind(); vbo.allocate(data, len(data)); vbo.release()
            orig_vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
            orig_vbo.create(); orig_vbo.setUsagePattern(QOpenGLBuffer.StaticDraw); orig_vbo.bind(); orig_vbo.allocate(data, len(data)); orig_vbo.release()
            # Precompute triangle edge indices once per mesh for fast Blender-style GL_LINES wireframe overlay
            t_idx = p['t']
            edges = np.stack([t_idx[:, 0], t_idx[:, 1], t_idx[:, 1], t_idx[:, 2], t_idx[:, 2], t_idx[:, 0]], axis=1).ravel()
            p['edges'] = edges
            wdata = np.ascontiguousarray(p['v'].astype(np.float32)[edges], dtype=np.float32).tobytes()
            wvbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
            wvbo.create(); wvbo.setUsagePattern(QOpenGLBuffer.DynamicDraw); wvbo.bind(); wvbo.allocate(wdata, len(wdata)); wvbo.release()
            self.gpu.append({'vbo': vbo, 'orig_vbo': orig_vbo, 'size': len(data), 'count': p['t'].size,
                             'wire_vbo': wvbo, 'wire_size': len(wdata), 'wire_count': int(edges.size),
                             'tex': textures[key], 'opaque': p['opaque'],
                             'skin': p['tex_name'] == 'face_bsm_alp.ftex',
                             'hair': hairshape.is_hair(p['material'], p['tex_name']) and p['tex_name'] != 'face_bsm_alp.ftex',
                             'part': texproj.strand_part(p['tex_name']), 'name': p['tex_name'],
                             'split': p['tex_name'] in getattr(self, 'split', set())})
        self._upload_skin()
        self.part_tex = {}
        self._upload_textures()

    # ---- GL -----------------------------------------------------------------------------
    def initializeGL(self):
        self.f = self.context().functions()
        self.prog = QOpenGLShaderProgram(self)
        self.prog.addShaderFromSourceCode(QOpenGLShader.Vertex, VERT)
        self.prog.addShaderFromSourceCode(QOpenGLShader.Fragment, FRAG)
        self.prog.link()
        self.wire_prog = QOpenGLShaderProgram(self)
        self.wire_prog.addShaderFromSourceCode(QOpenGLShader.Vertex, WIRE_VERT)
        self.wire_prog.addShaderFromSourceCode(QOpenGLShader.Fragment, WIRE_FRAG)
        self.wire_prog.link()
        self.f.glClearColor(0.18, 0.20, 0.24, 1.0)
        if self.pending:
            self._upload()
            self.pending = None

    def _photo_rects(self):
        """(photo rect, model rect) in widget pixels, letterboxed to the photo's aspect."""
        from PySide6.QtCore import QRectF
        W, H = self.width(), self.height()
        pw, ph = self.photo.width(), self.photo.height()

        def fit(x, y, w, h):
            s = min(w / pw, h / ph)
            return QRectF(x + (w - pw * s) / 2, y + (h - ph * s) / 2, pw * s, ph * s)
        if self.mode == 'side':
            return fit(0, 0, W / 2, H), fit(W / 2, 0, W / 2, H)
        r = fit(0, 0, W, H)
        return r, r

    def _photo_camera(self):
        """World -> NDC through the photo's affine camera (pixel = M @ [X, 1]), depth along its axis."""
        M, d = self.cam
        pw, ph = self.photo.width(), self.photo.height()
        c = np.array([self.center.x(), self.center.y(), self.center.z()])
        span = 0.3
        rows = [list(2 * M[0] / pw + [0, 0, 0, -1]), list(-2 * M[1] / ph + [0, 0, 0, 1]),
                list(-d / span) + [float(d @ c) / span], [0, 0, 0, 1]]
        return QMatrix4x4(*[float(v) for row in rows for v in row])

    def paintGL(self):
        f = self.f
        lm = getattr(self, 'light_mode', 'studio')
        if lm == 'day':
            f.glClearColor(0.24, 0.27, 0.33, 1.0)
        elif lm == 'night':
            f.glClearColor(0.09, 0.11, 0.16, 1.0)
        else:
            f.glClearColor(0.18, 0.20, 0.24, 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if not self.gpu:
            return
        f.glEnable(GL_DEPTH_TEST)
        compare = self.mode != 'free' and self.can_compare()
        mv = QMatrix4x4()
        if compare:
            photo_rect, model_rect = self._photo_rects()
            dpr = self.devicePixelRatioF()
            f.glViewport(int(model_rect.x() * dpr), int((self.height() - model_rect.bottom()) * dpr),
                         int(model_rect.width() * dpr), int(model_rect.height() * dpr))
            mvp = self._photo_camera()
        else:
            f.glViewport(0, 0, int(self.width() * self.devicePixelRatioF()), int(self.height() * self.devicePixelRatioF()))
            proj = QMatrix4x4()
            proj.perspective(28.0, self.width() / max(self.height(), 1), 0.05, 10.0)
            mv.translate(self.pan_x, self.pan_y, -self.dist)
            mv.rotate(self.roll, 0, 0, 1)
            mv.rotate(self.pitch, 1, 0, 0)
            mv.rotate(self.yaw, 0, 1, 0)
            mv.translate(-self.center)
            mvp = proj * mv
        self._mvp = None if compare else np.array(mvp.data(), np.float64).reshape(4, 4).T  # for pick()
        self._mv = None if compare else np.array(mv.data(), np.float64).reshape(4, 4).T  # for sculpting
        lmode_val = 1.0 if lm == 'day' else (2.0 if lm == 'night' else 0.0)

        def _draw_passes(use_orig=False):
            adj_u = self.orig_adj if use_orig else self.adj
            cols_u = self.orig_cols if use_orig else self.cols
            omb_u = self.orig_ombre if use_orig else self.ombre
            osp_u = self.orig_ombre_split if use_orig else self.ombre_split
            self.prog.bind()
            self.prog.setUniformValue('mvp', mvp)
            self.prog.setUniformValue('mv', mv)
            self.prog.setUniformValue1i(self.prog.uniformLocation('tex'), 0)
            self.prog.setUniformValue1i(self.prog.uniformLocation('hairW'), 1)
            self.prog.setUniformValue1i(self.prog.uniformLocation('nrmTex'), 2)
            self.prog.setUniformValue1i(self.prog.uniformLocation('srmTex'), 3)
            self.prog.setUniformValue1f(self.prog.uniformLocation('nrmIsAG'), 1.0 if getattr(self, 'nrm_is_ag', False) else 0.0)
            self.prog.setUniformValue1f(self.prog.uniformLocation('lightMode'), lmode_val)
            self.prog.setUniformValue(self.prog.uniformLocation('adj'), QVector4D(*adj_u))
            self.prog.setUniformValue(self.prog.uniformLocation('hOmbre'), QVector4D(*omb_u))
            self.prog.setUniformValue1f(self.prog.uniformLocation('hOmbreSplit'), float(osp_u))
            for i, part in ((1, 'scalp'), (2, 'brow'), (3, 'beard'), (4, 'beard3d')):
                self.prog.setUniformValue(self.prog.uniformLocation(f'h{i}'), QVector3D(*cols_u[part][0]))
                self.prog.setUniformValue(self.prog.uniformLocation(f'h{i}b'), QVector2D(*cols_u[part][1]))
                self.prog.setUniformValue(self.prog.uniformLocation(f'h{i}d'), QVector4D(*cols_u[part][2]))
            for pass_ in (0, 1, 2):
                if pass_ == 2:
                    f.glEnable(GL_BLEND)
                    f.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
                    f.glDepthMask(False)
                self.prog.setUniformValue1f(self.prog.uniformLocation('pass_'), float(pass_))
                for g in self.gpu:
                    if g['opaque'] != (pass_ == 0):
                        continue
                    g['tex'].bind(0)
                    if g['skin'] and self.hair_w_tex is not None:
                        self.hair_w_tex.bind(1)
                    use_nrm = g['skin'] and getattr(self, 'nrm_tex', None) is not None
                    use_srm = use_nrm and getattr(self, 'srm_tex', None) is not None
                    if use_nrm:
                        self.nrm_tex.bind(2)
                    if use_srm:
                        self.srm_tex.bind(3)
                    self.prog.setUniformValue1f(self.prog.uniformLocation('hasNrm'), 1.0 if use_nrm else 0.0)
                    self.prog.setUniformValue1f(self.prog.uniformLocation('hasSrm'), 1.0 if use_srm else 0.0)
                    recolor_skin = g['skin'] and 'face_bsm_alp.ftex' not in getattr(self, 'final_tex', set())
                    self.prog.setUniformValue1f(self.prog.uniformLocation('skinTex'), 1.0 if recolor_skin else 0.0)
                    recolor = g['hair'] and g['name'] not in getattr(self, 'final_tex', set())
                    self.prog.setUniformValue1f(self.prog.uniformLocation('hairTex'), 1.0 if recolor else 0.0)
                    self.prog.setUniformValue1f(self.prog.uniformLocation('splitTex'), 1.0 if g['split'] else 0.0)
                    self.prog.setUniformValue(self.prog.uniformLocation('h0'), QVector3D(*cols_u[g['part']][0]))
                    self.prog.setUniformValue(self.prog.uniformLocation('h0b'), QVector2D(*cols_u[g['part']][1]))
                    self.prog.setUniformValue(self.prog.uniformLocation('h0d'), QVector4D(*cols_u[g['part']][2]))
                    vb = g['orig_vbo'] if (use_orig and 'orig_vbo' in g) else g['vbo']
                    vb.bind()
                    locs = []
                    for name, off, size in (('pos', 0, 3), ('nrm', 12, 3), ('tan', 24, 4), ('uv', 40, 2)):
                        loc = self.prog.attributeLocation(name)
                        if loc >= 0:
                            self.prog.enableAttributeArray(loc)
                            self.prog.setAttributeBuffer(loc, GL_FLOAT, off, size, 48)
                            locs.append(loc)
                    f.glDrawArrays(GL_TRIANGLES, 0, g['count'])
                    for loc in locs:
                        self.prog.disableAttributeArray(loc)
                    vb.release()
            f.glDepthMask(True)
            f.glDisable(GL_BLEND)
            self.prog.release()

        split_ba = bool(getattr(self, 'before_after', False)) and not compare
        if split_ba:
            dpr_s = self.devicePixelRatioF()
            W_px = max(1, int(round(self.width() * dpr_s)))
            H_px = max(1, int(round(self.height() * dpr_s)))
            sx_px = int(np.clip(round(self.split_x * W_px), 1, max(1, W_px - 1)))
            f.glEnable(GL_SCISSOR_TEST)
            f.glScissor(0, 0, sx_px, H_px)
            f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            _draw_passes(use_orig=True)
            f.glScissor(sx_px, 0, max(1, W_px - sx_px), H_px)
            f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            _draw_passes(use_orig=False)
            f.glDisable(GL_SCISSOR_TEST)
            f.glScissor(0, 0, W_px, H_px)
        else:
            _draw_passes(use_orig=False)
        # Blender-style wireframe mesh overlay pass (GL_LINES, depth-tested against solid surface!)
        wire_active = bool(self.show_wireframe or (self.brush and self.brush.get('wireframe', False)))
        if wire_active and not compare and getattr(self, 'wire_prog', None) is not None:
            f.glEnable(GL_BLEND)
            f.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA)
            f.glDepthMask(False)
            self.wire_prog.bind()
            self.wire_prog.setUniformValue('mvp', mvp)
            pos_loc = self.wire_prog.attributeLocation('pos')
            col_loc = self.wire_prog.uniformLocation('wireCol')
            for part, g in zip(self.parts, self.gpu):
                if 'wire_vbo' not in g or not g['wire_count']:
                    continue
                if self.brush is not None:
                    elig = self._eligible(part)
                    if elig is None:
                        continue
                # Highlight skin wireframe in crisp Blender cyan-blue, hair/beard wireframe in subtle violet-blue
                wcol = QVector4D(0.32, 0.72, 1.0, 0.36) if g['skin'] else QVector4D(0.68, 0.58, 1.0, 0.26)
                self.wire_prog.setUniformValue(col_loc, wcol)
                g['wire_vbo'].bind()
                self.wire_prog.enableAttributeArray(pos_loc)
                self.wire_prog.setAttributeBuffer(pos_loc, GL_FLOAT, 0, 3, 12)
                f.glDrawArrays(GL_LINES, 0, g['wire_count'])
                self.wire_prog.disableAttributeArray(pos_loc)
                g['wire_vbo'].release()
            self.wire_prog.release()
            f.glDepthMask(True)
            f.glDisable(GL_BLEND)
        # Restore full-widget OpenGL state before QPainter: leaving GL_DEPTH_TEST on, glViewport clipped to
        # model_rect (right half in side-by-side mode), or active texture unit != 0 hid the photo in Tab 03 Compare!
        f.glDisable(GL_DEPTH_TEST)
        f.glActiveTexture(GL_TEXTURE0)
        dpr = self.devicePixelRatioF()
        f.glViewport(0, 0, int(self.width() * dpr), int(self.height() * dpr))
        if compare:  # the photo itself, on top (overlay, with transparency) or on the left
            from PySide6.QtGui import QPainter
            p = QPainter(self)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.setOpacity(self.photo_alpha if self.mode == 'overlay' else 1.0)
            p.drawImage(photo_rect, self.photo)
            p.end()
        if split_ba:
            from PySide6.QtCore import QPointF, QRectF
            from PySide6.QtGui import QColor, QFont, QPainter, QPen
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            sx = float(self.split_x * self.width())
            p.setPen(QPen(QColor(240, 244, 252, 235), 2.0))
            p.drawLine(QPointF(sx, 0), QPointF(sx, float(self.height())))
            cy = self.height() * 0.5
            pill = QRectF(sx - 19, cy - 13, 38, 26)
            p.setBrush(QColor(20, 24, 34, 230))
            p.setPen(QPen(QColor(96, 165, 250), 1.6))
            p.drawRoundedRect(pill, 12, 12)
            ft = QFont(p.font())
            ft.setBold(True)
            ft.setPointSize(8)
            p.setFont(ft)
            p.setPen(QColor(240, 244, 252))
            p.drawText(pill, Qt.AlignCenter, '< >')
            import lang as _lang
            for txt, rx in ((_lang.T('SEBELUM'), 12), (_lang.T('SESUDAH'), self.width() - 94)):
                r = QRectF(rx, 10, 82, 24)
                p.setBrush(QColor(15, 18, 26, 200))
                p.setPen(QPen(QColor(80, 92, 118), 1.0))
                p.drawRoundedRect(r, 6, 6)
                p.setPen(QColor(240, 244, 252))
                p.drawText(r, Qt.AlignCenter, txt)
            p.end()
        if self.brush and not compare:
            from PySide6.QtCore import QPointF
            from PySide6.QtGui import QColor, QPainter, QPen
            p = QPainter(self)
            front_only = self.brush.get('front_only', True)
            if self.brush.get('points', True) and self._mvp is not None:
                pts = []
                view_dir = self._mv[2, :3] if self._mv is not None else None
                hc = np.array([self.center.x(), self.center.y(), self.center.z()], np.float64)
                for part in self.parts:
                    allowed = self._eligible(part)
                    if allowed is None:
                        continue
                    v_arr = np.asarray(part['cur'], np.float64)
                    sx, sy, _, ok = self._project(v_arr)
                    m_ok = ok & allowed
                    if front_only and view_dir is not None:
                        if self.is_skin(part):
                            m_ok &= (normals(v_arr.astype(np.float32), part['t']) @ self._mv[:3, :3].T)[:, 2] > 0.14
                        else:
                            rel = v_arr - hc[None]
                            m_ok &= ((rel / (np.linalg.norm(rel, axis=1, keepdims=True) + 1e-6)) @ view_dir) > 0.0
                    sel = np.nonzero(m_ok)[0]
                    if len(sel):
                        pts.append(np.stack([sx[sel], sy[sel]], 1))
                if pts:
                    pts = np.vstack(pts)
                    pts = pts[::max(1, len(pts) // 12000)]   # enough to show where they are
                    p.setPen(QPen(QColor(120, 200, 255, 115), 2))
                    p.drawPoints([QPointF(float(x), float(y)) for x, y in pts])
                if self._cursor is not None:
                    g = self._brush_weights(self._cursor.x(), self._cursor.y())
                    for sets, col in (((g or {}).get('parts', []), QColor(255, 70, 170)),
                                      ((g or {}).get('mirror', []), QColor(255, 170, 60))):
                        p.setPen(QPen(col, 3.5))
                        for i, idx, _w in sets:
                            sx, sy, _, _ = self._project(np.asarray(self.parts[i]['cur'], np.float64)[idx])
                            p.drawPoints([QPointF(float(x), float(y)) for x, y in zip(sx, sy)])
            if self._cursor is not None:
                p.setRenderHint(QPainter.Antialiasing)
                ring_col = QColor(56, 189, 248) if front_only else QColor(251, 146, 60)
                p.setPen(QPen(ring_col, 1.6))
                r = self.brush['radius']
                p.drawEllipse(self._cursor, r, r)
            p.end()

    # ---- mouse --------------------------------------------------------------------------
    def mousePressEvent(self, e):
        self.last = e.position()
        self.press, self.dragged, self.button = e.position(), 0.0, e.button()
        self._grab = None
        if self.before_after and self.mode == 'free' and e.button() == Qt.LeftButton:
            sx = self.split_x * self.width()
            if abs(e.position().x() - sx) <= 16:
                self._drag_split = True
                self.setCursor(Qt.SplitHCursor)
                return
        if self.brush and e.button() == Qt.LeftButton and not (e.modifiers() & Qt.AltModifier):
            self._grab = self._brush_weights(e.position().x(), e.position().y())
            if self._grab:
                self.sculpt_undo = (self.sculpt_undo + [self._snapshot()])[-30:]
                self.sculpt_redo = []

    def _eligible(self, p):
        """Bool per vertex: what the brush may move in this part (the head's skin / hair / 3D beard / both), or None:
        nothing."""
        target = (self.brush or {}).get('target', 'hair')
        if 'nosc' not in p:
            return None
        if target == 'head':
            return np.ones(len(p['v']), bool) if self.is_skin(p) else None
        if p['opaque'] or not hairshape.is_hair(p['material'], p['tex_name']):
            return None
        kind = p['beard'][0] if p.get('beard') is not None else np.zeros(len(p['v']), np.uint8)
        m = np.ones(len(p['v']), bool) if target == 'all' else (kind > 0 if target == 'beard' else kind == 0)
        return m if m.any() else None

    def _project(self, v):
        c = np.hstack([v, np.ones((len(v), 1))]) @ self._mvp.T
        ok = c[:, 3] > 1e-6
        w_, h_ = self.width(), self.height()
        sx = (c[:, 0] / np.where(ok, c[:, 3], 1) + 1) / 2 * w_
        sy = (1 - c[:, 1] / np.where(ok, c[:, 3], 1)) / 2 * h_
        return sx, sy, c[:, 3], ok

    def _brush_weights(self, x, y):
        """[(part index, vertex indices, weights)] under the brush at widget (x, y).
        When `front_only` is True (default), blocks 180-deg opposite-side & back-facing vertices on ALL
        targets (skin via view-space normal + radial hemisphere, hair/beard via 3D front hemisphere + tight
        18 mm depth window). When `front_only` is False, allows sculpting straight through opposite sides."""
        if getattr(self, '_mvp', None) is None:
            return None
        w_, h_ = self.width(), self.height()
        front_only = self.brush.get('front_only', True)
        view_dir = self._mv[2, :3] if getattr(self, '_mv', None) is not None else np.array([0.0, 0.0, 1.0])
        hc = np.array([self.center.x(), self.center.y(), self.center.z()], np.float64)
        r, hits, nearest = self.brush['radius'], [], None
        for i, p in enumerate(self.parts):
            allowed = self._eligible(p)
            if allowed is None:
                continue
            v = np.asarray(p['cur'], np.float64)
            c = np.hstack([v, np.ones((len(v), 1))]) @ self._mvp.T
            ok = (c[:, 3] > 1e-6) & allowed
            if front_only:
                rel = v - hc[None]
                rad_facing = (rel / (np.linalg.norm(rel, axis=1, keepdims=True) + 1e-6)) @ view_dir
                if self.is_skin(p):
                    # Skin: strictly front-facing normals + front hemisphere (never grabs 180° opposite side!)
                    ok &= (normals(v.astype(np.float32), p['t']) @ self._mv[:3, :3].T)[:, 2] > 0.16
                    ok &= rad_facing > -0.15
                else:
                    # Hair & 3D beard cards are double-sided: hemisphere lock blocks back-of-head 180° points!
                    ok &= rad_facing > 0.02
            sx = (c[:, 0] / np.where(ok, c[:, 3], 1) + 1) / 2 * w_
            sy = (1 - c[:, 1] / np.where(ok, c[:, 3], 1)) / 2 * h_
            d = np.hypot(sx - x, sy - y)
            sel = np.nonzero(ok & (d < r))[0]
            if len(sel):
                hits.append((i, sel, d[sel], c[sel, 3]))
                m = c[sel, 3].min()
                nearest = m if nearest is None else min(nearest, m)
        if not hits:
            return None
        out = []
        depth_band = 0.018 if front_only else 10.0  # 18 mm tight front shell vs full 180° through-sculpt
        for i, sel, d, depth in hits:
            front = depth < nearest + depth_band
            if front.any():
                t = d[front] / r
                out.append((i, sel[front], (self.brush['strength'] * (1 - t * t) ** 2).astype(np.float32)))
        per_px = 2 * nearest * np.tan(np.radians(14.0)) / max(h_, 1)  # perspective(28 deg)
        mirror = []
        if self.brush.get('mirror') and self.hair_params is not None:
            cx = float(self.hair_params['c'][0])
            for i, idx, w in out:   # the nearest point to each one's mirror image, within 6 mm, same part
                p = self.parts[i]
                v = np.asarray(p['cur'], np.float64)
                allowed = np.nonzero(self._eligible(p))[0]
                m = v[idx] * [-1, 1, 1] + [2 * cx, 0, 0]
                best, dist = np.zeros(len(idx), int), np.full(len(idx), np.inf)
                for a in range(0, len(allowed), 4096):
                    cand = allowed[a:a + 4096]
                    d2 = ((m[:, None, :] - v[cand][None]) ** 2).sum(-1)
                    j = d2.argmin(1)
                    closer = d2[np.arange(len(idx)), j] < dist
                    best[closer], dist[closer] = cand[j[closer]], d2[np.arange(len(idx)), j][closer]
                keep = (dist < 0.006 ** 2) & ~np.isin(best, idx)
                if keep.any():
                    mirror.append((i, best[keep], w[keep]))
        return {'parts': out, 'per_px': per_px, 'mirror': mirror}

    def _offsets(self, p):
        k = self.sculpt_key(p)
        a = self.sculpt.get(k)
        if a is None or len(a) != len(p['v']):
            a = self.sculpt[k] = np.zeros((len(p['v']), 3), np.float32)
        return a

    def _sculpt_move(self, dx, dy, shift=False):
        """One brush step for a mouse move of (dx, dy) px: grab moves the grabbed points in the view plane;
        smooth / inflate work where the brush is now."""
        mode = self.brush.get('mode', 'grab')
        g = self._grab
        if mode != 'grab':
            g = self._brush_weights(self._cursor.x(), self._cursor.y()) if self._cursor is not None else None
            if not g:
                return
        R = self._mv[:3, :3]                       # world -> view: rows are the view axes in world space
        move = ((R[0] * dx - R[1] * dy) * g['per_px']).astype(np.float32)
        touched = set()
        for sets, flip in ((g['parts'], 1.0), (g.get('mirror', []), -1.0)):
            for i, idx, w in sets:
                p = self.parts[i]
                a = self._offsets(p)
                if mode == 'grab':
                    a[idx] += w[:, None] * (move * [flip, 1, 1])
                elif mode == 'draw':  # the area out along its mean normal (0.4 mm per step at full strength)
                    nrm = normals(np.asarray(p['cur'], np.float32), p['t'])[idx]
                    n = (nrm * w[:, None]).sum(0)
                    n /= np.linalg.norm(n) + 1e-9
                    a[idx] += w[:, None] * n[None] * (-0.0004 if shift else 0.0004)
                elif mode == 'inflate':  # 0.4 mm per step at full strength, along the surface normal
                    nrm = normals(np.asarray(p['cur'], np.float32), p['t'])[idx]
                    a[idx] += w[:, None] * nrm * (-0.0004 if shift else 0.0004)
                else:  # smooth the sculpt itself (kinks from grabbing), not the cards: averaging positions
                    acc = np.zeros_like(a)  # collapsed the thin hair cards
                    cnt = np.zeros(len(a), np.float32)
                    t = p['t']
                    for a_, b_, c_ in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                        np.add.at(acc, t[:, a_], a[t[:, b_]] + a[t[:, c_]])
                        np.add.at(cnt, t[:, a_], 2)
                    avg = acc[idx] / np.maximum(cnt[idx], 1)[:, None]
                    a[idx] += w[:, None] * 0.5 * (avg - a[idx])
                touched.add(i)
        if any(self.is_skin(self.parts[i]) for i in touched):  # the small things on the skin follow live
            touched |= {i for i, p in enumerate(self.parts) if not self.is_skin(p)
                        and not hairshape.is_hair(p['material'], p['tex_name'])}
        self.makeCurrent()
        for i in touched:
            self._write(self.parts[i], self.gpu[i])
        self.doneCurrent()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Z and e.modifiers() & Qt.ControlModifier:
            self.undo_sculpt()
            return
        if e.key() == Qt.Key_Y and e.modifiers() & Qt.ControlModifier:
            self.redo_sculpt()
            return
        if self.brush and e.key() == Qt.Key_BracketLeft:
            self.radius_step.emit(-10)
            return
        if self.brush and e.key() == Qt.Key_BracketRight:
            self.radius_step.emit(10)
            return
        super().keyPressEvent(e)

    def mouseMoveEvent(self, e):
        if getattr(self, '_drag_split', False):
            self.split_x = float(np.clip(e.position().x() / max(self.width(), 1), 0.05, 0.95))
            self.update()
            return
        if self.before_after and self.mode == 'free' and self.last is None:
            sx = self.split_x * self.width()
            if abs(e.position().x() - sx) <= 16:
                self.setCursor(Qt.SplitHCursor)
            elif not self.brush:
                self.setCursor(Qt.ArrowCursor)
        if self.brush:
            self._cursor = e.position()
            self.update()
        if self.last is not None and self._grab:
            d = e.position() - self.last
            self.last = e.position()
            self.dragged = getattr(self, 'dragged', 0.0) + abs(d.x()) + abs(d.y())
            self._sculpt_move(d.x(), d.y(), bool(e.modifiers() & Qt.ShiftModifier))
            self.update()
            return
        if self.last is None:
            if self.hover_pick:  # rest a moment, then report the point (the preview is not free)
                self._hover_pos = e.position()
                if not self._hover_timer.isActive():  # follows the moving cursor (a restart waited for a stop)
                    self._hover_timer.start()
            return
        d = e.position() - self.last
        self.last = e.position()
        self.dragged = getattr(self, 'dragged', 0.0) + abs(d.x()) + abs(d.y())
        b = getattr(self, 'button', Qt.LeftButton)
        if self.brush and b == Qt.LeftButton and not (e.modifiers() & Qt.AltModifier):
            return  # sculpting, nothing under the brush: no orbit (Alt+drag or the middle button orbits)
        if b == Qt.RightButton:  # pan in the view plane, at the model's distance
            k = self.dist * 0.0016
            self.pan_x += d.x() * k
            self.pan_y -= d.y() * k
        elif b == Qt.MiddleButton:  # free: roll with sideways moves, no limit on tilting over
            self.roll += d.x() * 0.5
            self.pitch += d.y() * 0.5
        else:
            self.yaw += d.x() * 0.5
            self.pitch = max(-80.0, min(80.0, self.pitch + d.y() * 0.5))
        self.update()

    def _hover_now(self):
        p = self._hover_pos
        if p is None or getattr(self, '_mvp', None) is None:
            return
        hit = pick(self.parts, self._mvp, (self.width(), self.height()), p.x(), p.y())
        self.hovered.emit(*(hit or ('', 0.0, 0.0)))

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self._cursor = None
        if self.brush:
            self.update()
        self._hover_timer.stop()
        if self.hover_pick:
            self.hovered.emit('', 0.0, 0.0)

    def mouseReleaseEvent(self, e):
        if getattr(self, '_drag_split', False):
            self._drag_split = False
            self.last = None
            return
        self.last = None
        if self._grab:
            self._grab = None
            if (self.brush or {}).get('target') == 'head':  # the hair and beard on the skin catch up
                self.set_sliders(self._sliders)
            self.sculpted.emit()
            return
        if e.button() == Qt.LeftButton and getattr(self, 'dragged', 99) < 4 and getattr(self, '_mvp', None) is not None:
            hit = pick(self.parts, self._mvp, (self.width(), self.height()), e.position().x(), e.position().y())
            if hit:
                self.picked.emit(*hit)

    def mouseDoubleClickEvent(self, e):
        self.yaw = self.pitch = self.roll = self.pan_x = self.pan_y = 0.0
        self.dist = getattr(self, 'home_dist', 0.62)
        self.update()

    def wheelEvent(self, e):
        home = getattr(self, 'home_dist', 0.62)
        self.user_zoom = True
        self.dist = max(0.4 * home, min(3.2 * home, self.dist * (0.9 if e.angleDelta().y() > 0 else 1.1)))
        self.update()
