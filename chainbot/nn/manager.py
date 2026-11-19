"""Starts, pauses, resumes and stops training processes from the app.

Training runs in its own process (so the game stays responsive and the GPU work never blocks the
UI). The process reports through progress.json in the bot's folder; this class only holds the
process handle and the pause/stop events.
"""
from __future__ import annotations

import multiprocessing as mp
import time

from .store import BotStore


def _entry(base_dir, bot_id, opts, pause_ev, stop_ev):
    from .train import train_main
    train_main(base_dir, bot_id, opts, pause_ev, stop_ev)


class TrainingManager:
    def __init__(self, base=None):
        self.base = base
        self.store = BotStore(base)
        self.ctx = mp.get_context("spawn")
        self.jobs = {}

    def is_running(self, bot_id) -> bool:
        j = self.jobs.get(bot_id)
        return j is not None and j[0].is_alive()

    def is_paused(self, bot_id) -> bool:
        j = self.jobs.get(bot_id)
        return j is not None and j[0].is_alive() and j[1].is_set()

    def start(self, bot_id, opts=None):
        if self.is_running(bot_id):
            self.resume(bot_id)
            return
        pause_ev, stop_ev = self.ctx.Event(), self.ctx.Event()
        self.store.write_progress(bot_id, dict(status="training", stage="starting"))
        p = self.ctx.Process(target=_entry, args=(str(self.base) if self.base else None, bot_id, opts or {},
                                                  pause_ev, stop_ev), daemon=True)
        p.start()
        self.jobs[bot_id] = (p, pause_ev, stop_ev)

    def pause(self, bot_id):
        j = self.jobs.get(bot_id)
        if j and j[0].is_alive():
            j[1].set()

    def resume(self, bot_id):
        j = self.jobs.get(bot_id)
        if j and j[0].is_alive():
            j[1].clear()

    def stop(self, bot_id, wait=20.0):
        j = self.jobs.pop(bot_id, None)
        if not j:
            return
        p, pause_ev, stop_ev = j
        stop_ev.set()
        pause_ev.clear()
        p.join(wait)
        if p.is_alive():
            p.terminate()
            self.store.write_progress(bot_id, dict(status="stopped", stage="stopped (forced)"))

    def stop_all(self, wait=20.0):
        for bot_id in list(self.jobs):
            j = self.jobs[bot_id]
            j[2].set()
            j[1].clear()
        t_end = time.time() + wait
        for bot_id in list(self.jobs):
            p = self.jobs[bot_id][0]
            p.join(max(0.1, t_end - time.time()))
            if p.is_alive():
                p.terminate()
        self.jobs.clear()

    def status(self, bot_id) -> dict:
        """Progress as written by the trainer, corrected for a process that is no longer alive."""
        prog = self.store.read_progress(bot_id)
        alive = self.is_running(bot_id)
        st = prog.get("status", "idle")
        if not alive and st in ("training", "paused"):
            # the app (or the process) was closed mid-run: the checkpoint is still there
            prog["status"] = "interrupted"
        elif alive and self.is_paused(bot_id) and st == "training":
            prog["status"] = "pausing"
        prog["alive"] = alive
        return prog
