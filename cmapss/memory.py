"""Mémoire du PC pendant les longues files d'entraînements : la mesurer, la rendre, et attendre quand elle manque.

Le PC sert aussi à d'autres calculs : avant chaque entraînement, on attend qu'il reste assez de RAM et de mémoire de carte
graphique, et un entraînement qui échoue faute de mémoire est retenté après une pause.
"""
import gc
import os
import subprocess
import sys
import time

MIN_RAM = 4.0        # Go de RAM libres avant de lancer un entraînement
MIN_GPU = 3.5        # Go libres sur la carte graphique
MAX_OWN = 7.0        # au-delà (Go privés) quand la RAM manque, c'est ce processus le problème : il faut le relancer
GPU_SHARE = 0.85     # part de la carte que torch peut prendre : au-delà, Windows déborde dans la RAM
SIGNS = ("out of memory", "outofmemory", "bad allocation", "bad_alloc", "unable to allocate", "failed to allocate",
         "not enough memory", "cublas_status_alloc_failed")


def ram():
    """(RAM libre, mémoire privée de ce processus) en Go ; None hors Windows."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Status(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [(n, ctypes.c_ulonglong) for n in (
            "total", "free", "total_page", "free_page", "total_virtual", "free_virtual", "extended")]

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]

    kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    status, own = Status(length=ctypes.sizeof(Status)), Counters(cb=ctypes.sizeof(Counters))
    kernel.GlobalMemoryStatusEx(ctypes.byref(status))
    psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(own), own.cb)
    return status.free / 2 ** 30, own.private / 2 ** 30


def gpu_free():
    """Mémoire libre de la carte graphique (Go) d'après nvidia-smi, ou None."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30, check=True)
        return float(r.stdout.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _torch():
    torch = sys.modules.get("torch")
    return torch if torch is not None and torch.cuda.is_available() else None


def release():
    """Rend ce qui n'est plus utilisé (objets Python, réserve de la carte graphique)."""
    gc.collect()
    torch = _torch()
    if torch is not None:
        torch.cuda.empty_cache()


def limit_gpu(device):
    """Un réglage trop gros échoue alors franchement au lieu de ralentir et de remplir la RAM."""
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.set_per_process_memory_fraction(GPU_SHARE)


def report():
    """Rend la mémoire et dit où elle en est (texte à ajouter au journal)."""
    torch = _torch()
    peak = None if torch is None else torch.cuda.max_memory_reserved() / 2 ** 30
    release()
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()
    m = ram()
    parts = [] if m is None else [f"RAM libre {m[0]:.1f} Go", f"ce processus {m[1]:.1f} Go"]
    if peak:
        parts.append(f"pic carte {peak:.1f} Go")
    return f" [{', '.join(parts)}]" if parts else ""


def wait(every=60, log=print, sleep=time.sleep):
    """Attend qu'il reste assez de mémoire. Renvoie le nombre de secondes attendues."""
    waited = 0
    while True:
        release()
        m, g = ram(), gpu_free()
        short = []
        if m is not None and m[0] < MIN_RAM:
            if m[1] > MAX_OWN:
                raise SystemExit(f"ce processus occupe {m[1]:.1f} Go et la RAM manque : à relancer (reprise automatique)")
            short.append(f"RAM : {m[0]:.1f} Go libres sur {MIN_RAM} demandés")
        if g is not None and g < MIN_GPU:
            short.append(f"carte graphique : {g:.1f} Go libres sur {MIN_GPU} demandés")
        if not short:
            if waited:
                log(f"mémoire revenue après {waited / 60:.0f} min d'attente")
            return waited
        if waited % 600 < every:                                   # un message au début puis toutes les 10 minutes
            log(f"attente ({'; '.join(short)})")
        sleep(every)
        waited += every


def lacks_memory(error):
    return isinstance(error, MemoryError) or any(x in f"{type(error).__name__} {error}".lower() for x in SIGNS)


def patiently(job, tries=4, pause=120, log=print, sleep=time.sleep):
    """Lance `job()` quand la mémoire suffit ; s'il échoue faute de mémoire, attend puis retente.

    Renvoie (résultat, secondes passées à attendre). Les autres erreurs remontent tout de suite."""
    waited = 0
    for attempt in range(1, tries + 1):
        waited += wait(log=log, sleep=sleep)
        try:
            return job(), waited
        except Exception as error:
            if not lacks_memory(error) or attempt == tries:
                raise
            log(f"mémoire insuffisante ({type(error).__name__}) : essai {attempt + 1}/{tries} dans {pause * attempt} s")
        release()                                                  # hors du `except` : la trace retenait les tableaux
        sleep(pause * attempt)
        waited += pause * attempt
