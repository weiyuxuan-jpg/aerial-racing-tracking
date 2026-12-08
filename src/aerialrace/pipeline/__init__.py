"""End-to-end Stage C / D on any synthetic shot (used by the stage scripts and the RQ4 sweep).

stage_c.py   front end (CSRT + C1/C2/C3 registration, per-frame quality signals) and back end
             (ground point -> reference, Kalman + RTS, scores against ground truth, tuning)
stage_d.py   stop rule on Stage C trajectories, one-to-one matching to ground-truth stops
real.py      the whole pipeline on real footage (no ground truth): front end with a track-health
             monitor instead of oracle re-inits, back ends in px_ref (frame 0) and in a local
             reference (each frame its own, speeds in car sizes / s), stop-candidate checks
"""
