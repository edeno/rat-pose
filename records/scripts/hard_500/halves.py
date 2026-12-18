"""Split the rats of our own frames into two halves with about as many frames each.

Prints the rats of both halves, for ``train_shared.py --without-added``.
"""

import pandas as pd

images = pd.read_parquet("data-added/images.parquet")
frames = images[images.project_count == 0].animal.value_counts()
halves = [[], []]
for rat, _ in sorted(frames.items(), key=lambda item: (-item[1], item[0])):
    smaller = min(halves, key=lambda half: frames[half].sum())
    smaller.append(rat)
for half in halves:
    print(*sorted(half), "#", frames[half].sum(), "frames")
