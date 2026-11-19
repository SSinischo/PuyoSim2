"""Steering a falling-block piece to a placement with real inputs (hold, shifts, rotations, soft drop,
hard drop), re-planned against the actual movement rules before every press."""
from __future__ import annotations

from . import core as tc
from .engine import PH_FALL, plan_path


class TSteer:
    def __init__(self, interval=2):
        self.interval = max(1, int(interval))
        self.target = None          # TMove
        self.cool = 0
        self.failed = False
        self.turn = -1

    def set_target(self, mv):
        self.target = mv
        self.cool = 0
        self.failed = False
        self.turn = -1

    def clear(self):
        self.target = None

    def update(self, player):
        """Set this frame's inputs on the player. Call once per frame while a target is set."""
        pc = player.piece
        inp = player.inp
        mv = self.target
        if pc is None or mv is None or player.phase != PH_FALL:
            return
        if self.turn != player.turn_id:
            self.turn = player.turn_id
        if mv.hold and not player.turn_held:
            if player.can_hold and player.rules.hold:
                inp.hold = True
                self.cool = self.interval
                return
            # holding is not possible any more: place the current piece instead, where it falls
            self.failed = True
        self.cool -= 1
        if self.cool > 0:
            if inp is not None and getattr(self, "_holding_down", False):
                inp.down = True
            return
        flag = (2 if pc.kick == 4 else 1) if pc.rotated else 0
        path = None if self.failed else plan_path(player.board, pc.type, pc.x, pc.y, pc.rot,
                                                  (mv.x, mv.y, mv.rot, mv.spin), player.rules.tspin_minis, flag)
        if path and pc.resets >= player.m.ttiming.move_resets - 2:
            path = None                   # out of lock resets: settle for where the piece is
        self._holding_down = False
        if path is None:
            self.failed = True
            inp.hard = player.rules.hard_drop
            inp.down = not player.rules.hard_drop
            return
        if not path or path == ["D"]:
            if player.rules.hard_drop:
                inp.hard = True
            else:
                inp.down = True
            return
        act = path[0]
        if act == "L":
            inp.left = True
        elif act == "R":
            inp.right = True
        elif act == "B":
            inp.cw = True
        elif act == "A":
            inp.ccw = True
        else:                         # soft drop into a slot (spins need the piece to stay unlocked)
            inp.down = True
            self._holding_down = True
            return
        self.cool = self.interval
