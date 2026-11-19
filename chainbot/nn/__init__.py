"""Neural-network bots: features, the policy/value network, bot storage and training."""

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:  # torch missing or broken: bots fall back to the search AI
    HAVE_TORCH = False
