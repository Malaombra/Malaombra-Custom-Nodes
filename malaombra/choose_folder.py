"""The window of Windows that chooses a folder. A page of the browser cannot know the path of a folder of this PC."""
from __future__ import annotations

import sys
import threading

_open = threading.Lock()
CANCELLED = 0x800704C7


def choose(start: str = "") -> dict:
    """The chosen folder, or none when the window was closed."""
    if sys.platform != "win32":
        raise ValueError("Write the path of the folder here")
    if not _open.acquire(blocking=False):
        raise ValueError("The window to choose the folder is already open")
    try:
        return {"folder": _ask(start)}
    except OSError as error:
        raise ValueError("Windows did not open the window: write the path of the folder") from error
    finally:
        _open.release()


def _ask(start: str) -> str:
    import ctypes
    from ctypes import POINTER, WINFUNCTYPE, byref, c_long, c_ulong, c_void_p, c_wchar_p, wintypes
    import uuid

    ole, shell, user = ctypes.OleDLL("ole32"), ctypes.OleDLL("shell32"), ctypes.WinDLL("user32")
    user.CreateWindowExW.restype = wintypes.HWND
    user.CreateWindowExW.argtypes = [c_ulong, c_wchar_p, c_wchar_p, c_ulong, *[ctypes.c_int] * 4, *[c_void_p] * 4]
    user.DestroyWindow.argtypes = user.SetForegroundWindow.argtypes = [wintypes.HWND]
    ole.CoTaskMemFree.argtypes, ole.CoTaskMemFree.restype = [c_void_p], None
    guid = lambda text: ctypes.create_string_buffer(uuid.UUID(text).bytes_le, 16)

    def call(thing, place, *values, types=()):
        """A method of a COM object, by its place in the table."""
        table = ctypes.cast(thing, POINTER(POINTER(c_void_p))).contents
        return WINFUNCTYPE(c_long, c_void_p, *types)(table[place])(thing, *values)

    def must(result):
        if result < 0:
            raise OSError(result & 0xFFFFFFFF)

    ole.CoInitializeEx(None, 2)  # this thread has a window
    dialog, item, first, owner = c_void_p(), c_void_p(), c_void_p(), None
    try:
        ole.CoCreateInstance(guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7"), None, 1, guid("D57C7288-D4AD-4768-BE02-9D969532D960"), byref(dialog))
        must(call(dialog, 9, 0x20 | 0x40, types=(c_ulong,)))  # SetOptions: folders, of the disk
        must(call(dialog, 17, "The folder to enlarge", types=(c_wchar_p,)))  # SetTitle
        try:
            if start:
                shell.SHCreateItemFromParsingName(c_wchar_p(start), None, guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"), byref(first))
                call(dialog, 12, first, types=(c_void_p,))  # SetFolder
        except OSError:
            pass  # the folder of the last time is gone
        # An invisible window that is always on top: ComfyUI has none, and the dialog would open behind the board.
        owner = user.CreateWindowExW(0x8 | 0x80, "STATIC", "", 0x80000000, 0, 0, 0, 0, None, None, None, None)
        user.SetForegroundWindow(owner)
        result = call(dialog, 3, owner, types=(wintypes.HWND,)) & 0xFFFFFFFF  # Show
        if result == CANCELLED:
            return ""
        must(c_long(result).value)
        must(call(dialog, 20, byref(item), types=(c_void_p,)))  # GetResult
        name = c_void_p()
        must(call(item, 5, 0x80058000, byref(name), types=(c_ulong, c_void_p)))  # GetDisplayName: the path
        path = ctypes.wstring_at(name.value)
        ole.CoTaskMemFree(name)
        return path
    finally:
        for thing in (item, first, dialog):
            if thing:
                call(thing, 2)  # Release
        if owner:
            user.DestroyWindow(owner)
        ctypes.WinDLL("ole32").CoUninitialize()
