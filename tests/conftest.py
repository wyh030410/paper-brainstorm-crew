"""Give agent construction a dummy key so tests never call the network.

AutoGen builds the Anthropic client while ``brainstorm`` is imported, and
that client refuses to construct without a key. A placeholder is enough:
nothing in the suite starts a chat.
"""

import os

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-not-a-real-key")
