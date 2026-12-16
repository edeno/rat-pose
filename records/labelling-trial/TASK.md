Label body points on rats seen from above. You are measuring how accurate careful labels are, so
honest confidence matters more than filling in every point.

1. Read labelling-guide.md and examples.png (human labels drawn on other frames).
2. For each frame number you were given, open crops/NNN.png (800 x 800, brightened) with the Read
   tool, one at a time. Yellow marks along the edges show pixel positions every 100 pixels.
   You may enlarge part of a crop with a short PIL script saved to out/, and convert back.
3. Place by looking. Do not write code that detects points, and open no files outside this folder.
4. After labelling a frame, draw your points on it, look at the picture, and correct it if needed.
   Drawing several frames on one sheet is fine.
5. Write out/BATCH.json, where x and y are pixels in the 800 x 800 crop:
   {"frames": {"000": {"greenLED": {"state": "placed", "x": 410, "y": 233, "confidence": 0.95},
                       "nose": {"state": "hidden", "confidence": 0.7}}}}
   Give every point in the guide for every frame. confidence is the chance, 0 to 1, that the point
   is within a tenth of a body length of where a careful person would put it or, if hidden, that a
   careful person would also call it hidden.
