"""Stage A - camera-motion estimation from the static background (proposal 5.3; owner R1).

features.py     grid-bucketed Shi-Tomasi corners, pyramidal KLT with forward-backward check
homography.py   RANSAC + least-squares fit, quality quantities, corner error
frame2frame.py  H_{t-1<-t} with quality flags (C1 building block)
direct.py       warp-then-refine registration to a keyframe or the reference (C2, C3)
chains.py       C1 / C2 / C3 composition into frame 0, with optional overlay / car masks
matching.py     SIFT registration to a fixed reference (extension; independent check)
"""
