"""Stage B - reference frame, ground-point proxy and units (proposal 5.4; owner R1).

ground_point.py  box centre / bottom-centre proxies, mapping into the reference frame
local.py         local reference: each frame its own (steps H_{t<-t-1}, car-size track, speeds in
                 car sizes / s), for shots on which the chain into frame 0 degenerates
Positions are in reference-image pixels (px_ref); m/s only for metrically calibrated shots.
"""
