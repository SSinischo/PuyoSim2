"""Neural-network bots: features, the policy/value network, bot storage and training."""
from importlib.util import find_spec

# Whether PyTorch is installed. It is loaded by the first neural bot that plays, not when the app starts: that would
# take over a second and 470 MB for a session that may use search AIs only.
HAVE_TORCH = find_spec("torch") is not None
