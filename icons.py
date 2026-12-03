"""Modern Tabler Crisp Thin vector SVG icon provider for Okarin Face Generator.

Renders crisp 24x24 geometric thin-line (1.5px stroke) vector SVG icons on demand
through PySide6.QtSvg at 2x HiDPI resolution with LRU caching and live theme-aware
re-tinting across all 5 Okarin Studio Dark accent palettes.

Icon geometry follows the Tabler Icons design system (MIT License, https://tabler.io/icons).
"""
from functools import lru_cache
import weakref

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

# Default theme palette (updated live by apply_theme() when user switches accent theme)
_THEME = {
    'accent': '#3b82f6',
    'on_acc': '#ffffff',
}

# Weak registry of bound widgets: (weakref(widget), name, role, size, checked_name)
_BOUND = []

# Stroke width tuned for Tabler Crisp Thin (Blender 4.x / CAD aesthetic)
STROKE_W = 1.5

# 24x24 viewBox SVG inner elements (Tabler Crisp Thin style, MIT-compatible geometry)
PATHS = {
    # ---- Left Sidebar Navigation (7 Tabs) ----
    'nav_photo': (
        '<path d="M12 13a3 3 0 1 0 0 -6a3 3 0 0 0 0 6z"/>'
        '<path d="M6.201 18.744a4 4 0 0 1 3.799 -2.744h4a4 4 0 0 1 3.798 2.741"/>'
        '<rect x="3" y="3" width="18" height="18" rx="4"/>'
    ),
    'nav_generate': (
        '<path d="M16 18a2 2 0 0 1 2 2a2 2 0 0 1 2 -2a2 2 0 0 1 -2 -2a2 2 0 0 1 -2 2zm0 -12a2 2 0 0 1 2 2a2 2 0 0 1 2 -2a2 2 0 0 1 -2 -2a2 2 0 0 1 -2 2zm-7 12a6 6 0 0 1 6 -6a6 6 0 0 1 -6 -6a6 6 0 0 1 -6 6a6 6 0 0 1 6 6z"/>'
    ),
    'nav_shape': (
        '<path d="M12 3l8 4.5v9l-8 4.5l-8 -4.5v-9l8 -4.5"/>'
        '<path d="M12 12l8 -4.5"/>'
        '<path d="M12 12v9"/>'
        '<path d="M12 12l-8 -4.5"/>'
    ),
    'nav_editor': (
        '<path d="M12 21a9 9 0 0 1 0 -18c4.97 0 9 3.582 9 8c0 1.06 -.474 2.078 -1.318 2.828c-.844 .75 -1.989 1.172 -3.182 1.172h-2.5a2 2 0 0 0 -1 3.75a1.3 1.3 0 0 1 -1 2.25"/>'
        '<circle cx="8.5" cy="10.5" r="1"/>'
        '<circle cx="12.5" cy="7.5" r="1"/>'
        '<circle cx="16.5" cy="10.5" r="1"/>'
    ),
    'nav_preview': (
        '<path d="M10 12a2 2 0 1 0 4 0a2 2 0 0 0 -4 0"/>'
        '<path d="M21 12c-2.4 4 -5.4 6 -9 6c-3.6 0 -6.6 -2 -9 -6c2.4 -4 5.4 -6 9 -6c3.6 0 6.6 2 9 6"/>'
    ),
    'nav_install': (
        '<path d="M12 21l-8 -4.5v-9l8 -4.5l8 4.5v4.5"/>'
        '<path d="M12 12l8 -4.5"/>'
        '<path d="M12 12v9"/>'
        '<path d="M12 12l-8 -4.5"/>'
        '<path d="M15 18h7"/>'
        '<path d="M19 15l3 3l-3 3"/>'
    ),
    'nav_settings': (
        '<path d="M10.325 4.317c.426 -1.756 2.924 -1.756 3.35 0a1.724 1.724 0 0 0 2.573 1.066c1.543 -.94 3.31 .826 2.37 2.37a1.724 1.724 0 0 0 1.065 2.572c1.756 .426 1.756 2.924 0 3.35a1.724 1.724 0 0 0 -1.066 2.573c.94 1.543 -.826 3.31 -2.37 2.37a1.724 1.724 0 0 0 -2.572 1.065c-.426 1.756 -2.924 1.756 -3.35 0a1.724 1.724 0 0 0 -2.573 -1.066c-1.543 .94 -3.31 -.826 -2.37 -2.37a1.724 1.724 0 0 0 -1.065 -2.572c-1.756 -.426 -1.756 -2.924 0 -3.35a1.724 1.724 0 0 0 1.066 -2.573c-.94 -1.543 .826 -3.31 2.37 -2.37c1 .608 2.296 .07 2.572 -1.065z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),

    # ---- Header / Chrome / Chevrons / Arrows ----
    'sidebar_collapse': (
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<path d="M9 4v16"/>'
        '<path d="M15 10l-2 2l2 2"/>'
    ),
    'sidebar_expand': (
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<path d="M9 4v16"/>'
        '<path d="M14 10l2 2l-2 2"/>'
    ),
    'chevron_up': '<path d="M6 15l6 -6l6 6"/>',
    'chevron_down': '<path d="M6 9l6 6l6 -6"/>',
    'chevron_right': '<path d="M9 6l6 6l-6 6"/>',
    'arrow_right': '<path d="M5 12h14"/><path d="M13 18l6 -6"/><path d="M13 6l6 6"/>',
    'arrow_left': '<path d="M5 12h14"/><path d="M5 12l6 6"/><path d="M5 12l6 -6"/>',
    'maximize': (
        '<path d="M4 8v-2a2 2 0 0 1 2 -2h2"/>'
        '<path d="M4 16v2a2 2 0 0 0 2 2h2"/>'
        '<path d="M16 4h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M16 20h2a2 2 0 0 0 2 -2v-2"/>'
    ),
    'check': '<path d="M5 12l5 5l10 -10"/>',

    # ---- Project / File / Action Buttons ----
    'folder_open': (
        '<path d="M5 19l2.757 -7.351a1 1 0 0 1 .936 -.649h12.307a1 1 0 0 1 .986 1.164l-.996 5.211a2 2 0 0 1 -1.964 1.625h-14.026a2 2 0 0 1 -2 -2v-11a2 2 0 0 1 2 -2h4l3 3h7a2 2 0 0 1 2 2v2"/>'
    ),
    'save': (
        '<path d="M6 4h10l4 4v10a2 2 0 0 1 -2 2h-12a2 2 0 0 1 -2 -2v-12a2 2 0 0 1 2 -2"/>'
        '<circle cx="12" cy="14" r="2"/>'
        '<path d="M14 4v4h-6v-4"/>'
    ),
    'photo_plus': (
        '<path d="M15 8h.01"/>'
        '<path d="M12.5 21h-6.5a3 3 0 0 1 -3 -3v-12a3 3 0 0 1 3 -3h12a3 3 0 0 1 3 3v6.5"/>'
        '<path d="M3 16l5 -5c.928 -.893 2.072 -.893 3 0l4 4"/>'
        '<path d="M14 14l1 -1c.67 -.644 1.45 -.824 2.182 -.54"/>'
        '<path d="M16 19h6"/><path d="M19 16v6"/>'
    ),
    'star': (
        '<path d="M12 17.75l-6.172 3.245l1.179 -6.873l-5 -4.867l6.9 -1l3.086 -6.253l3.086 6.253l6.9 1l-5 4.867l1.179 6.873z"/>'
    ),
    'target': (
        '<circle cx="12" cy="12" r=".8" fill="currentColor"/>'
        '<circle cx="12" cy="12" r="7"/>'
        '<path d="M12 3v2"/><path d="M12 19v2"/><path d="M3 12h2"/><path d="M19 12h2"/>'
    ),
    'trash': (
        '<path d="M4 7h16"/>'
        '<path d="M10 11v6"/><path d="M14 11v6"/>'
        '<path d="M5 7l1 12a2 2 0 0 0 2 2h8a2 2 0 0 0 2 -2l1 -12"/>'
        '<path d="M9 7v-3a1 1 0 0 1 1 -1h4a1 1 0 0 1 1 1v3"/>'
    ),
    'search': (
        '<circle cx="10.5" cy="10.5" r="7"/>'
        '<path d="M21 21l-5.5 -5.5"/>'
    ),
    'database_search': (
        '<ellipse cx="11" cy="6" rx="7" ry="3"/>'
        '<path d="M4 6v6c0 1.657 3.134 3 7 3"/>'
        '<path d="M18 6v4"/>'
        '<path d="M4 12v6c0 1.545 2.724 2.816 6.22 2.98"/>'
        '<circle cx="17.5" cy="17.5" r="3"/>'
        '<path d="M20 20l2 2"/>'
    ),
    'bolt': (
        '<path d="M13 3v7h6l-8 11v-7h-6l8 -11"/>'
    ),
    'refresh': (
        '<path d="M20 11a8.1 8.1 0 0 0 -15.5 -2m-.5 -4v4h4"/>'
        '<path d="M4 13a8.1 8.1 0 0 0 15.5 2m.5 4v-4h-4"/>'
    ),
    'batch': (
        '<path d="M12 3l8 4.5l-8 4.5l-8 -4.5l8 -4.5"/>'
        '<path d="M4 12l8 4.5l8 -4.5"/>'
        '<path d="M4 16.5l8 4.5l8 -4.5"/>'
    ),
    'export': (
        '<path d="M4 13a8 8 0 0 1 7 7a6 6 0 0 0 3 -5a9 9 0 0 0 6 -8a3 3 0 0 0 -3 -3a9 9 0 0 0 -8 6a6 6 0 0 0 -5 3"/>'
        '<path d="M7 14a6 6 0 0 0 -3 6a6 6 0 0 0 6 -3"/>'
        '<circle cx="15" cy="9" r="1"/>'
    ),

    # ---- Tab 03 Blender Sculpt Rail ----
    'orbit': (
        '<path d="M12 3a9 9 0 0 1 8.485 6"/>'
        '<path d="M21 4.5v4.5h-4.5"/>'
        '<path d="M12 21a9 9 0 0 1 -8.485 -6"/>'
        '<path d="M3 19.5v-4.5h4.5"/>'
        '<circle cx="12" cy="12" r="3.2"/>'
    ),
    'grab': (
        '<path d="M8 13v-7.5a1.5 1.5 0 0 1 3 0v5.5"/>'
        '<path d="M11 5.5v-1.5a1.5 1.5 0 0 1 3 0v7"/>'
        '<path d="M14 6.5a1.5 1.5 0 0 1 3 0v5.5"/>'
        '<path d="M17 8.5a1.5 1.5 0 0 1 3 0v5.5a6 6 0 0 1 -6 6h-2h.208a6 6 0 0 1 -5.012 -2.7l-.196 -.3c-.312 -.479 -1.407 -2.388 -3.286 -5.728a1.5 1.5 0 0 1 .536 -2.022a1.867 1.867 0 0 1 2.28 .28l1.47 1.47"/>'
    ),
    'draw': (
        '<path d="M3 21v-4a4 4 0 1 1 4 4h-4"/>'
        '<path d="M21 3a16 16 0 0 0 -12.8 10.2"/>'
        '<path d="M21 3a16 16 0 0 1 -10.2 12.8"/>'
        '<path d="M10.6 9a9 9 0 0 1 4.4 4.4"/>'
    ),
    'inflate': (
        '<circle cx="12" cy="12" r="8.5"/>'
        '<path d="M12 8.5v7"/>'
        '<path d="M8.5 12h7"/>'
    ),
    'smooth': (
        '<path d="M12 3l1.8 5.2a2 2 0 0 0 1.2 1.2l5 1.6l-5 1.6a2 2 0 0 0 -1.2 1.2l-1.8 5.2l-1.8 -5.2a2 2 0 0 0 -1.2 -1.2l-5 -1.6l5 -1.6a2 2 0 0 0 1.2 -1.2z"/>'
        '<path d="M5 4v3"/><path d="M3.5 5.5h3"/>'
        '<path d="M19 17v3"/><path d="M17.5 18.5h3"/>'
    ),
    'shield_lock': (
        '<path d="M11.46 20.846a12 12 0 0 1 -7.96 -14.846a12 12 0 0 0 8.5 -3a12 12 0 0 0 8.5 3a12 12 0 0 1 -.09 7.06"/>'
        '<path d="M9 12l2 2l4 -4"/>'
    ),
    'shield_open': (
        '<path d="M12 3a12 12 0 0 0 8.5 3a12 12 0 0 1 -8.5 15a12 12 0 0 1 -8.5 -15a12 12 0 0 0 8.5 -3"/>'
        '<path d="M4 4l16 16"/>'
    ),
    'wireframe': (
        '<circle cx="12" cy="12" r="9"/>'
        '<ellipse cx="12" cy="12" rx="4" ry="9"/>'
        '<path d="M3.6 9h16.8"/>'
        '<path d="M3.6 15h16.8"/>'
    ),
    'symmetry': (
        '<path d="M12 3v18" stroke-dasharray="2.5 2.5"/>'
        '<path d="M8.5 7l-4.5 5l4.5 5v-10z"/>'
        '<path d="M15.5 7l4.5 5l-4.5 5v-10z"/>'
    ),
    'vertices': (
        '<circle cx="6" cy="6" r="2"/>'
        '<circle cx="18" cy="6" r="2"/>'
        '<circle cx="6" cy="18" r="2"/>'
        '<circle cx="18" cy="18" r="2"/>'
        '<path d="M8 6h8"/><path d="M6 8v8"/><path d="M18 8v8"/><path d="M8 18h8"/>'
    ),
    'undo': (
        '<path d="M9 14l-4 -4l4 -4"/>'
        '<path d="M5 10h11a4 4 0 1 1 0 8h-1"/>'
    ),
    'redo': (
        '<path d="M15 14l4 -4l-4 -4"/>'
        '<path d="M19 10h-11a4 4 0 1 0 0 8h1"/>'
    ),
    'reset_ccw': (
        '<path d="M4.05 11a8 8 0 1 1 .5 4m-.5 5v-5h5"/>'
    ),

    # ---- Tab 04 Photoshop Texture Studio Rail ----
    'clone': (
        '<path d="M5 19h14"/>'
        '<path d="M5 15h14a1 1 0 0 1 1 1v2a1 1 0 0 1 -1 1h-14a1 1 0 0 1 -1 -1v-2a1 1 0 0 1 1 -1z"/>'
        '<path d="M9 15v-2.2a2 2 0 0 1 .4 -1.2l.6 -.8a3.2 3.2 0 0 1 -.8 -2.1a2.8 2.8 0 0 1 5.6 0a3.2 3.2 0 0 1 -.8 2.1l.6 .8a2 2 0 0 1 .4 1.2v2.2"/>'
    ),
    'blur_drop': (
        '<path d="M7.502 19.423c2.602 2.105 6.395 2.105 8.996 0c2.602 -2.105 3.262 -5.708 1.566 -8.546l-4.89 -7.26c-.42 -.625 -1.287 -.803 -1.936 -.397a1.376 1.376 0 0 0 -.41 .397l-4.893 7.26c-1.695 2.838 -1.035 6.441 1.567 8.546z"/>'
    ),
    'eyedropper': (
        '<path d="M11 7l6 6"/>'
        '<path d="M4 16l11.7 -11.7a1 1 0 0 1 1.4 0l2.6 2.6a1 1 0 0 1 0 1.4l-11.7 11.7h-4v-4z"/>'
    ),
    'eraser': (
        '<path d="M19 20h-10.5l-4.21 -4.3a1 1 0 0 1 0 -1.41l10 -10a1 1 0 0 1 1.41 0l5 5a1 1 0 0 1 0 1.41l-9.2 9.3"/>'
        '<path d="M18 13.3l-6.3 -6.3"/>'
    ),
    'history': (
        '<path d="M12 8v4l2 2"/>'
        '<path d="M3.05 11a9 9 0 1 1 .5 4m-.5 5v-5h5"/>'
    ),
    'tattoo': (
        '<path d="M20 12l-2 .5a6 6 0 0 1 -6.5 -6.5l.5 -2l8 8"/>'
        '<path d="M20 12a8 8 0 1 1 -8 -8"/>'
        '<path d="M9.5 14.5l2 -2"/>'
    ),
    'beard': (
        '<path d="M5 10a7 7 0 0 1 14 0v2c0 4.5 -3.134 8.5 -7 8.5s-7 -4 -7 -8.5v-2z"/>'
        '<path d="M8.5 14c1.2 -.9 2.3 -.9 3.5 0c1.2 -.9 2.3 -.9 3.5 0"/>'
        '<path d="M9 17.2c1.8 .9 4.2 .9 6 0"/>'
    ),
    'zoom_in': (
        '<circle cx="10" cy="10" r="7"/>'
        '<path d="M7 10h6"/><path d="M10 7v6"/>'
        '<path d="M21 21l-6 -6"/>'
    ),
    'link': (
        '<path d="M9 15l6 -6"/>'
        '<path d="M11 6l.463 -.536a5 5 0 0 1 7.071 7.072l-.534 .464"/>'
        '<path d="M13 18l-.397 .534a5.068 5.068 0 0 1 -7.127 0a4.972 4.972 0 0 1 0 -7.071l.524 -.463"/>'
    ),
    'unlink': (
        '<path d="M17 22v-2"/><path d="M9 15l6 -6"/>'
        '<path d="M11 6l.463 -.536a5 5 0 0 1 7.071 7.072l-.534 .464"/>'
        '<path d="M13 18l-.397 .534a5.068 5.068 0 0 1 -7.127 0a4.972 4.972 0 0 1 0 -7.071l.524 -.463"/>'
        '<path d="M20 17h2"/><path d="M2 7h2"/><path d="M7 2v2"/>'
    ),
    'clean_shave': (
        '<path d="M19 20h-10.5l-4.21 -4.3a1 1 0 0 1 0 -1.41l10 -10a1 1 0 0 1 1.41 0l5 5a1 1 0 0 1 0 1.41l-9.2 9.3"/>'
        '<path d="M18 13.3l-6.3 -6.3"/>'
    ),
    'bandage': (
        '<path d="M14 12l0 .01"/><path d="M10 12l0 .01"/><path d="M12 10l0 .01"/><path d="M12 14l0 .01"/>'
        '<path d="M4.5 12.5l8 -8a4.94 4.94 0 0 1 7 7l-8 8a4.94 4.94 0 0 1 -7 -7"/>'
    ),
    'check_circle': (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M9 12l2 2l4 -4"/>'
    ),
    'palette': (
        '<path d="M12 21a9 9 0 0 1 0 -18c4.97 0 9 3.582 9 8c0 1.06 -.474 2.078 -1.318 2.828c-.844 .75 -1.989 1.172 -3.182 1.172h-2.5a2 2 0 0 0 -1 3.75a1.3 1.3 0 0 1 -1 2.25"/>'
        '<circle cx="8.5" cy="10.5" r="1"/><circle cx="12.5" cy="7.5" r="1"/><circle cx="16.5" cy="10.5" r="1"/>'
    ),

    # ---- Picker Dialog ----
    'list_view': (
        '<path d="M9 6h11"/><path d="M9 12h11"/><path d="M9 18h11"/>'
        '<path d="M5 6v.01"/><path d="M5 12v.01"/><path d="M5 18v.01"/>'
    ),
    'grid_view': (
        '<rect x="4" y="4" width="6" height="6" rx="1"/>'
        '<rect x="14" y="4" width="6" height="6" rx="1"/>'
        '<rect x="4" y="14" width="6" height="6" rx="1"/>'
        '<rect x="14" y="14" width="6" height="6" rx="1"/>'
    ),

    # ---- Gelombang 2: Before/After Split, Blender OBJ Bridge, Multi-Layer Studio ----
    'split_view': (
        '<rect x="3" y="4" width="18" height="16" rx="2"/>'
        '<path d="M12 3v18"/>'
        '<path d="M8 10l-2 2l2 2"/>'
        '<path d="M16 10l2 2l-2 2"/>'
    ),
    'blender_obj': (
        '<path d="M12 3l8 4.5v9l-8 4.5l-8 -4.5v-9l8 -4.5"/>'
        '<path d="M12 12l8 -4.5"/>'
        '<path d="M12 12v9"/>'
        '<path d="M12 12l-8 -4.5"/>'
    ),
    'layers': (
        '<path d="M12 4l8 4l-8 4l-8 -4l8 -4"/>'
        '<path d="M4 12l8 4l8 -4"/>'
        '<path d="M4 16l8 4l8 -4"/>'
    ),
    'eye_on': (
        '<circle cx="12" cy="12" r="2.2"/>'
        '<path d="M21 12c-2.4 4 -5.4 6 -9 6c-3.6 0 -6.6 -2 -9 -6c2.4 -4 5.4 -6 9 -6c3.6 0 6.6 2 9 6"/>'
    ),
    'eye_off': (
        '<path d="M10.585 10.587a2 2 0 0 0 2.829 2.828"/>'
        '<path d="M16.681 16.673a8.717 8.717 0 0 1 -4.681 1.327c-3.6 0 -6.6 -2 -9 -6c1.272 -2.12 2.712 -3.678 4.32 -4.674m2.86 -1.146a9.055 9.055 0 0 1 1.82 -.18c3.6 0 6.6 2 9 6c-.666 1.11 -1.379 2.067 -2.138 2.87"/>'
        '<path d="M3 3l18 18"/>'
    ),
    'plus': (
        '<path d="M12 5v14"/><path d="M5 12h14"/>'
    ),
    'copy': (
        '<rect x="8" y="8" width="12" height="12" rx="2"/>'
        '<path d="M16 8v-2a2 2 0 0 0 -2 -2h-8a2 2 0 0 0 -2 2v8a2 2 0 0 0 2 2h2"/>'
    ),
}


@lru_cache(maxsize=512)
def pixmap(name: str, color: str = '#c9d1e0', size: int = 16, stroke: float = STROKE_W) -> QPixmap:
    """Render one Tabler Crisp Thin SVG icon to a 2x HiDPI QPixmap."""
    body = PATHS.get(name, '')
    if not body:
        return QPixmap()
    body = body.replace('currentColor', color)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="{stroke}" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    ).encode('utf-8')
    dpr = 2
    px = size * dpr
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)
    QSvgRenderer(QByteArray(svg)).render(p, QRectF(0, 0, px, px))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def make_icon(name: str, role: str = 'default', size: int = 16, checked_name: str = None) -> QIcon:
    """Build a multi-state QIcon (normal, active/hover, checked, disabled) matching the active theme."""
    acc = _THEME['accent']
    on_acc = _THEME['on_acc']
    chk = checked_name or name

    ic = QIcon()
    if role == 'primary':
        ic.addPixmap(pixmap(name, on_acc, size), QIcon.Normal, QIcon.Off)
        ic.addPixmap(pixmap(name, on_acc, size), QIcon.Active, QIcon.Off)
        ic.addPixmap(pixmap(name, '#8b93a6', size), QIcon.Disabled, QIcon.Off)
    elif role == 'nav':
        ic.addPixmap(pixmap(name, '#8b93a6', size), QIcon.Normal, QIcon.Off)
        ic.addPixmap(pixmap(name, '#edf0f5', size), QIcon.Active, QIcon.Off)
        ic.addPixmap(pixmap(chk, acc, size), QIcon.Normal, QIcon.On)
        ic.addPixmap(pixmap(chk, acc, size), QIcon.Active, QIcon.On)
        ic.addPixmap(pixmap(name, '#555d6e', size), QIcon.Disabled, QIcon.Off)
    elif role == 'rail':
        ic.addPixmap(pixmap(name, '#a9b3c6', size), QIcon.Normal, QIcon.Off)
        ic.addPixmap(pixmap(name, '#ffffff', size), QIcon.Active, QIcon.Off)
        ic.addPixmap(pixmap(chk, on_acc, size), QIcon.Normal, QIcon.On)
        ic.addPixmap(pixmap(chk, on_acc, size), QIcon.Active, QIcon.On)
        ic.addPixmap(pixmap(name, '#555d6e', size), QIcon.Disabled, QIcon.Off)
    elif role == 'rail_safe':
        # Checked = emerald shield locked (180 deg safe); Unchecked = amber open warning
        ic.addPixmap(pixmap(name, '#fcd34d', size), QIcon.Normal, QIcon.Off)
        ic.addPixmap(pixmap(name, '#fde68a', size), QIcon.Active, QIcon.Off)
        ic.addPixmap(pixmap(chk, '#6ee7b7', size), QIcon.Normal, QIcon.On)
        ic.addPixmap(pixmap(chk, '#a7f3d0', size), QIcon.Active, QIcon.On)
    elif role == 'danger':
        ic.addPixmap(pixmap(name, '#fca5a5', size), QIcon.Normal, QIcon.Off)
        ic.addPixmap(pixmap(name, '#fecaca', size), QIcon.Active, QIcon.Off)
        ic.addPixmap(pixmap(name, '#6e4c53', size), QIcon.Disabled, QIcon.Off)
    elif role == 'muted':
        ic.addPixmap(pixmap(name, '#8b93a6', size), QIcon.Normal, QIcon.Off)
        ic.addPixmap(pixmap(name, '#edf0f5', size), QIcon.Active, QIcon.Off)
        ic.addPixmap(pixmap(chk, acc, size), QIcon.Normal, QIcon.On)
        ic.addPixmap(pixmap(name, '#555d6e', size), QIcon.Disabled, QIcon.Off)
    elif role == 'checkable':
        ic.addPixmap(pixmap(name, '#b7c0d0', size), QIcon.Normal, QIcon.Off)
        ic.addPixmap(pixmap(name, '#ffffff', size), QIcon.Active, QIcon.Off)
        ic.addPixmap(pixmap(chk, on_acc, size), QIcon.Normal, QIcon.On)
        ic.addPixmap(pixmap(chk, on_acc, size), QIcon.Active, QIcon.On)
        ic.addPixmap(pixmap(name, '#555d6e', size), QIcon.Disabled, QIcon.Off)
    elif role == 'ok':
        ic.addPixmap(pixmap(name, '#6ee7b7', size), QIcon.Normal, QIcon.Off)
    elif role == 'warn':
        ic.addPixmap(pixmap(name, '#fcd34d', size), QIcon.Normal, QIcon.Off)
    else:  # 'default' standard dark studio button
        ic.addPixmap(pixmap(name, '#c4ccd9', size), QIcon.Normal, QIcon.Off)
        ic.addPixmap(pixmap(name, '#ffffff', size), QIcon.Active, QIcon.Off)
        ic.addPixmap(pixmap(chk, on_acc, size), QIcon.Normal, QIcon.On)
        ic.addPixmap(pixmap(name, '#5b6273', size), QIcon.Disabled, QIcon.Off)
    return ic


def set_icon(widget, name: str, role: str = 'default', size: int = 16, checked_name: str = None, bind: bool = True):
    """Apply a Tabler Crisp Thin icon to any QAbstractButton (or QLabel) and keep it theme-synced."""
    _apply_one(widget, name, role, size, checked_name)
    if bind:
        ref = weakref.ref(widget)
        # Replace any existing binding for the same widget so dynamic icon swaps (e.g. collapse/expand) stay fresh
        for i, entry in enumerate(_BOUND):
            w = entry[0]()
            if w is widget:
                _BOUND[i] = (ref, name, role, size, checked_name)
                return widget
        _BOUND.append((ref, name, role, size, checked_name))
    return widget


def _apply_one(widget, name: str, role: str, size: int, checked_name: str):
    if hasattr(widget, 'setIcon'):
        widget.setIcon(make_icon(name, role=role, size=size, checked_name=checked_name))
        widget.setIconSize(QSize(size, size))
        widget.setProperty('icon_name', name)
    elif hasattr(widget, 'setPixmap'):
        color_map = {
            'ok': '#6ee7b7',
            'warn': '#fcd34d',
            'accent': _THEME['accent'],
            'muted': '#8b93a6',
            'danger': '#fca5a5',
        }
        col = color_map.get(role, '#c4ccd9')
        widget.setPixmap(pixmap(name, col, size))
        widget.setProperty('icon_name', name)


def apply_theme(accent: str, on_acc: str):
    """Update active theme colors and live re-tint every bound icon widget."""
    _THEME['accent'] = accent
    _THEME['on_acc'] = on_acc
    alive = []
    for entry in _BOUND:
        w = entry[0]()
        if w is not None:
            try:
                _apply_one(w, entry[1], entry[2], entry[3], entry[4])
                alive.append(entry)
            except RuntimeError:
                pass
    _BOUND[:] = alive
