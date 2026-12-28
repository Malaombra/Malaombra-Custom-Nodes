"""Secrets of the user, in the Credential Manager of Windows: never in a workflow, in a file of the studio or in a log."""
from __future__ import annotations

import ctypes
import sys

GENERIC, THIS_PC, NOT_FOUND = 1, 2, 1168


def _windows():
    if sys.platform != "win32":
        raise ValueError("A token can be kept only on Windows, in its Credential Manager")
    from ctypes import wintypes

    class Credential(ctypes.Structure):
        _fields_ = [("flags", wintypes.DWORD), ("type", wintypes.DWORD), ("target", wintypes.LPWSTR), ("comment", wintypes.LPWSTR), ("written", wintypes.FILETIME),
                    ("size", wintypes.DWORD), ("blob", ctypes.c_void_p), ("persist", wintypes.DWORD), ("count", wintypes.DWORD), ("attributes", ctypes.c_void_p),
                    ("alias", wintypes.LPWSTR), ("user", wintypes.LPWSTR)]

    system = ctypes.WinDLL("advapi32", use_last_error=True)
    system.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(Credential))]
    system.CredWriteW.argtypes = [ctypes.POINTER(Credential), wintypes.DWORD]
    system.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    system.CredFree.argtypes, system.CredFree.restype = [ctypes.c_void_p], None
    return system, Credential


def _refused():
    raise ValueError(f"The Credential Manager of Windows refused (error {ctypes.get_last_error()})")


def read(name: str) -> str | None:
    if sys.platform != "win32":
        return None
    system, Credential = _windows()
    found = ctypes.POINTER(Credential)()
    if not system.CredReadW(name, GENERIC, 0, ctypes.byref(found)):
        return None if ctypes.get_last_error() == NOT_FOUND else _refused()
    try:
        return ctypes.string_at(found.contents.blob, found.contents.size).decode("utf-8")
    finally:
        system.CredFree(found)


def write(name: str, secret: str, user: str):
    system, Credential = _windows()
    data = secret.encode("utf-8")
    blob = ctypes.create_string_buffer(data, len(data))
    kept = Credential(type=GENERIC, target=name, size=len(data), blob=ctypes.cast(blob, ctypes.c_void_p), persist=THIS_PC, user=user)
    if not system.CredWriteW(ctypes.byref(kept), 0):
        _refused()


def forget(name: str):
    system, _ = _windows()
    if not system.CredDeleteW(name, GENERIC, 0) and ctypes.get_last_error() != NOT_FOUND:
        _refused()
