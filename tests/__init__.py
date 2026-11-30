"""Test package. Sets neutral SKILLUMINATI_DEV_* pins before any plugin module loads, so the
dev-harness runs (a1, a2, free) can be tested with made-up names and the tests never depend on
the author's own provider or models. Fake models only; nothing here makes a call."""

from __future__ import annotations

import os
import stat
import sys
import unittest
from pathlib import Path

DEV_PINS = {
    "SKILLUMINATI_DEV_PROVIDER": "dev-provider",
    "SKILLUMINATI_DEV_MODEL": "dev-small-model",
    "SKILLUMINATI_DEV_LARGE_MODEL": "dev-large-model",
    "SKILLUMINATI_DEV_HARM_MODEL": "dev-harm-model",
    "SKILLUMINATI_DEV_FREE_PROVIDER": "dev-free-provider",
    "SKILLUMINATI_DEV_FREE_MODEL": "dev-free-model:free",
}
os.environ.update(DEV_PINS)
os.environ.pop("SKILLUMINATI_DEV_FREE_COLUMN", None)

_BROAD_WINDOWS_SIDS = frozenset({"WD", "BU", "AU", "AN", "BG", "IU", "NU", "LG"})
_win32_cache: tuple[object, object, str] | None = None


def _windows_win32() -> tuple[object, object, str]:
    global _win32_cache
    if _win32_cache is not None:
        return _win32_cache
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(wintypes.LPWSTR), ctypes.POINTER(wintypes.ULONG),
    ]
    advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]

    tok = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), 0x8, ctypes.byref(tok)):
        raise OSError(ctypes.get_last_error(), "OpenProcessToken failed")
    try:
        needed = wintypes.DWORD()
        advapi32.GetTokenInformation(tok, 1, None, 0, ctypes.byref(needed))
        buf = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(tok, 1, buf, needed, ctypes.byref(needed)):
            raise OSError(ctypes.get_last_error(), "GetTokenInformation failed")
        sid_ptr = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
        sid_str = wintypes.LPWSTR()
        if not advapi32.ConvertSidToStringSidW(sid_ptr, ctypes.byref(sid_str)):
            raise OSError(ctypes.get_last_error(), "ConvertSidToStringSidW failed")
        try:
            user_sid = ctypes.cast(sid_str, ctypes.c_wchar_p).value
        finally:
            kernel32.LocalFree(sid_str)
    finally:
        kernel32.CloseHandle(tok)

    _win32_cache = (advapi32, kernel32, user_sid)
    return _win32_cache


def _windows_dacl(path: Path) -> tuple[str, list[tuple[str, str, str]], frozenset[str]]:
    """Return ``(dacl_flags, [(ace_type, ace_flags, trustee), ...], allowed_private_sids)`` for ``path``."""
    import ctypes
    from ctypes import wintypes

    advapi32, kernel32, user_sid = _windows_win32()
    sd = ctypes.c_void_p()
    rc = advapi32.GetNamedSecurityInfoW(str(path), 1, 0x4, None, None, None, None, ctypes.byref(sd))
    if rc != 0:
        raise OSError(rc, f"GetNamedSecurityInfoW failed for {path}")
    try:
        out = wintypes.LPWSTR()
        if not advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, 1, 0x4, ctypes.byref(out), None):
            raise OSError(ctypes.get_last_error(), f"ConvertSecurityDescriptorToStringSecurityDescriptorW failed for {path}")
        try:
            sddl = ctypes.cast(out, ctypes.c_wchar_p).value or ""
        finally:
            kernel32.LocalFree(out)
    finally:
        kernel32.LocalFree(sd)

    if not sddl.startswith("D:"):
        raise AssertionError(f"unexpected DACL SDDL for {path}: {sddl!r}")
    rest = sddl[2:]
    first_paren = rest.find("(")
    if first_paren < 0:
        return rest, [], frozenset({"SY", "BA", "OW", user_sid})

    flags = rest[:first_paren]
    aces: list[tuple[str, str, str]] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(rest[first_paren:], start=first_paren):
        if ch == "(":
            if depth == 0:
                start = idx + 1
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                parts = rest[start:idx].split(";")
                if len(parts) < 6:
                    raise AssertionError(f"malformed ACE {rest[start:idx]!r} in {sddl!r}")
                aces.append((parts[0], parts[1], parts[5]))
    return flags, aces, frozenset({"SY", "BA", "OW", user_sid})


def assert_private_dir(tc: unittest.TestCase, path: Path) -> None:
    """Assert 0o700 on POSIX; on Windows, assert writable dir + protected owner/admin/SYSTEM DACL."""
    path = Path(path)
    tc.assertTrue(path.is_dir(), path)
    mode = stat.S_IMODE(path.stat().st_mode)
    if os.name != "nt":
        tc.assertEqual(mode, 0o700)
        return

    tc.assertEqual(mode, 0o777)
    flags, aces, allowed = _windows_dacl(path)
    tc.assertNotIn("NO_ACCESS_CONTROL", flags, f"null DACL on {path}")
    allow = [ace for ace in aces if ace[0] in {"A", "XA"}]
    tc.assertTrue(allow, f"no allow ACEs on {path}: {aces!r}")
    if sys.version_info >= (3, 12):
        tc.assertIn("P", flags, f"expected protected 0o700 DACL on {path}, got D:{flags}")
        tc.assertTrue(
            all("ID" not in ace_flags and trustee in allowed for _, ace_flags, trustee in allow),
            f"unexpected allow ACEs on {path}: {allow!r}",
        )
        return
    tc.assertTrue(
        all(trustee not in _BROAD_WINDOWS_SIDS for _, _, trustee in allow),
        f"broad allow ACEs on {path}: {allow!r}",
    )


def assert_private_file(tc: unittest.TestCase, path: Path) -> None:
    """Assert 0o600 on POSIX; on Windows, assert writable file + owner/admin/SYSTEM-only DACL."""
    path = Path(path)
    tc.assertTrue(path.is_file(), path)
    mode = stat.S_IMODE(path.stat().st_mode)
    if os.name != "nt":
        tc.assertEqual(mode, 0o600)
        return

    tc.assertEqual(mode, 0o666)
    flags, aces, allowed = _windows_dacl(path)
    tc.assertNotIn("NO_ACCESS_CONTROL", flags, f"null DACL on {path}")
    allow = [ace for ace in aces if ace[0] in {"A", "XA"}]
    tc.assertTrue(allow, f"no allow ACEs on {path}: {aces!r}")
    if sys.version_info >= (3, 12):
        tc.assertTrue(
            all(trustee in allowed for _, _, trustee in allow),
            f"unexpected allow ACEs on {path}: {allow!r}",
        )
        return
    tc.assertTrue(
        all(trustee not in _BROAD_WINDOWS_SIDS for _, _, trustee in allow),
        f"broad allow ACEs on {path}: {allow!r}",
    )
