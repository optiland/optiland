"""Check, without VTK, that the machine can create a usable OpenGL context.

VTK on Windows needs ``wglChoosePixelFormatARB``. When the GPU driver is broken
or missing, Windows falls back to the generic GDI renderer, which does not
provide it. VTK then reports errors through its output window (a pop-up on
Windows) and the render call that follows can hang or crash the process. This
module asks the same question through plain WGL calls, which fail harmlessly,
so the 3D viewer can show a message instead of touching VTK.
"""

from __future__ import annotations

import sys
from functools import lru_cache

_PFD_DRAW_TO_WINDOW = 0x00000004
_PFD_SUPPORT_OPENGL = 0x00000020


def _wgl_has_arb_pixel_format() -> bool:
    """Return whether a WGL context exposes ``wglChoosePixelFormatARB``.

    Returns:
        True if a hidden 1x1 window can be given an OpenGL context and the
        context offers the extension VTK needs; False otherwise.
    """
    import ctypes
    from ctypes import wintypes

    class PixelFormatDescriptor(ctypes.Structure):
        _fields_ = [
            ("nSize", wintypes.WORD),
            ("nVersion", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("iPixelType", ctypes.c_ubyte),
            ("cColorBits", ctypes.c_ubyte),
            ("cRedBits", ctypes.c_ubyte),
            ("cRedShift", ctypes.c_ubyte),
            ("cGreenBits", ctypes.c_ubyte),
            ("cGreenShift", ctypes.c_ubyte),
            ("cBlueBits", ctypes.c_ubyte),
            ("cBlueShift", ctypes.c_ubyte),
            ("cAlphaBits", ctypes.c_ubyte),
            ("cAlphaShift", ctypes.c_ubyte),
            ("cAccumBits", ctypes.c_ubyte),
            ("cAccumRedBits", ctypes.c_ubyte),
            ("cAccumGreenBits", ctypes.c_ubyte),
            ("cAccumBlueBits", ctypes.c_ubyte),
            ("cAccumAlphaBits", ctypes.c_ubyte),
            ("cDepthBits", ctypes.c_ubyte),
            ("cStencilBits", ctypes.c_ubyte),
            ("cAuxBuffers", ctypes.c_ubyte),
            ("iLayerType", ctypes.c_ubyte),
            ("bReserved", ctypes.c_ubyte),
            ("dwLayerMask", wintypes.DWORD),
            ("dwVisibleMask", wintypes.DWORD),
            ("dwDamageMask", wintypes.DWORD),
        ]

    user32 = ctypes.WinDLL("user32")
    gdi32 = ctypes.WinDLL("gdi32")
    opengl32 = ctypes.WinDLL("opengl32")
    void_p = ctypes.c_void_p
    user32.CreateWindowExW.restype = void_p
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        void_p,
        void_p,
        void_p,
        void_p,
    ]
    user32.GetDC.restype = void_p
    user32.GetDC.argtypes = [void_p]
    user32.ReleaseDC.argtypes = [void_p, void_p]
    user32.DestroyWindow.argtypes = [void_p]
    gdi32.ChoosePixelFormat.argtypes = [void_p, ctypes.POINTER(PixelFormatDescriptor)]
    gdi32.SetPixelFormat.argtypes = [
        void_p,
        ctypes.c_int,
        ctypes.POINTER(PixelFormatDescriptor),
    ]
    opengl32.wglCreateContext.restype = void_p
    opengl32.wglCreateContext.argtypes = [void_p]
    opengl32.wglMakeCurrent.argtypes = [void_p, void_p]
    opengl32.wglDeleteContext.argtypes = [void_p]
    opengl32.wglGetProcAddress.restype = void_p
    opengl32.wglGetProcAddress.argtypes = [ctypes.c_char_p]

    hwnd = user32.CreateWindowExW(
        0, "STATIC", "", 0, 0, 0, 1, 1, None, None, None, None
    )
    if not hwnd:
        return False
    hdc = user32.GetDC(hwnd)
    context = None
    try:
        pfd = PixelFormatDescriptor()
        pfd.nSize = ctypes.sizeof(PixelFormatDescriptor)
        pfd.nVersion = 1
        pfd.dwFlags = _PFD_DRAW_TO_WINDOW | _PFD_SUPPORT_OPENGL
        pfd.cColorBits = 32
        pfd.cDepthBits = 24
        pixel_format = gdi32.ChoosePixelFormat(hdc, ctypes.byref(pfd))
        if not pixel_format or not gdi32.SetPixelFormat(
            hdc, pixel_format, ctypes.byref(pfd)
        ):
            return False
        context = opengl32.wglCreateContext(hdc)
        if not context or not opengl32.wglMakeCurrent(hdc, context):
            return False
        return bool(opengl32.wglGetProcAddress(b"wglChoosePixelFormatARB"))
    finally:
        if context:
            opengl32.wglMakeCurrent(None, None)
            opengl32.wglDeleteContext(context)
        user32.ReleaseDC(hwnd, hdc)
        user32.DestroyWindow(hwnd)


@lru_cache(maxsize=1)
def opengl_usable() -> bool:
    """Return whether VTK can be expected to open an OpenGL render window.

    Only Windows is probed; elsewhere the check passes and VTK decides. The
    result is cached for the life of the process.

    Returns:
        False when the Windows OpenGL driver cannot provide the context VTK
        needs, True otherwise.
    """
    if sys.platform != "win32":
        return True
    try:
        return _wgl_has_arb_pixel_format()
    except (OSError, AttributeError):
        return True
