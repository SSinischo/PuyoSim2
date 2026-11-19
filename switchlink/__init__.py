"""switchlink: play the real game on a console with the ChainBot AIs.

    screen  ->  capture  ->  vision  ->  tracker  ->  AI (chainbot.ai)  ->  inputs  ->  controller  ->  console

Nothing in ``chainbot`` depends on this package; this package reuses ``chainbot``'s rules kernel
and AIs. See README.md (setting it up) and HANDOFF.md (state of the work) in this folder.
"""
__version__ = "0.1.0"

CANON_W = 1280      # every frame is rectified to this size before anything is read from it
CANON_H = 720
