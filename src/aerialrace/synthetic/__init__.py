"""Synthetic shots with exact ground truth (proposal 6.2; owner R4).

camera.py      programmed / follow camera path -> world-to-frame homographies
track.py       centre line, speed profile, stop ground truth, rival cars
car.py         car sprite and its ground-truth geometry
occluders.py   static bridge / shadow bands the cars pass under (RQ4)
difficulty.py  one-factor-at-a-time difficulty knobs on top of a scenario (RQ4)
generator.py   rendering (blur, noise) and ground-truth export
"""
