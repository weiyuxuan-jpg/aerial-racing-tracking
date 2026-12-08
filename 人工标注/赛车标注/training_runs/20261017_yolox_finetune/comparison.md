| video | model | kind (training data) | setting | P | R | F1 | AP | TP | FN | FP | IoU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overtaking | yolox_l | baseline (COCO only) | car | 0.624 | 0.975 | 0.761 | 0.920 | 159 | 4 | 96 | 0.94 |
| overtaking | yolox_l | baseline (COCO only) | vehicle | 0.569 | 0.982 | 0.721 | 0.863 | 160 | 3 | 121 | 0.93 |
| overtaking | yolox_l | baseline (COCO only) | car@0.1 | 0.471 | 1.000 | 0.640 | 0.920 | 163 | 0 | 183 | 0.94 |
| overtaking | yolox_l | baseline (COCO only) | car@0.5 | 0.746 | 0.902 | 0.817 | 0.920 | 147 | 16 | 50 | 0.94 |
| overtaking | yolox_l | fine-tuned (single_lap) | car | 0.564 | 0.515 | 0.538 | 0.489 | 84 | 79 | 65 | 0.68 |
| overtaking | yolox_l | fine-tuned (single_lap) | vehicle | 0.564 | 0.515 | 0.538 | 0.489 | 84 | 79 | 65 | 0.68 |
| overtaking | yolox_l | fine-tuned (single_lap) | car@0.1 | 0.416 | 0.638 | 0.504 | 0.489 | 104 | 59 | 146 | 0.68 |
| overtaking | yolox_l | fine-tuned (single_lap) | car@0.5 | 0.731 | 0.301 | 0.426 | 0.489 | 49 | 114 | 18 | 0.70 |
| overtaking | yolox_s | baseline (COCO only) | car | 0.588 | 0.883 | 0.706 | 0.740 | 144 | 19 | 101 | 0.83 |
| overtaking | yolox_s | baseline (COCO only) | vehicle | 0.539 | 0.896 | 0.673 | 0.720 | 146 | 17 | 125 | 0.83 |
| overtaking | yolox_s | baseline (COCO only) | car@0.1 | 0.411 | 0.975 | 0.578 | 0.740 | 159 | 4 | 228 | 0.83 |
| overtaking | yolox_s | baseline (COCO only) | car@0.5 | 0.689 | 0.693 | 0.691 | 0.740 | 113 | 50 | 51 | 0.83 |
| overtaking | yolox_s | fine-tuned (single_lap) | car | 0.570 | 0.626 | 0.596 | 0.637 | 102 | 61 | 77 | 0.68 |
| overtaking | yolox_s | fine-tuned (single_lap) | vehicle | 0.570 | 0.626 | 0.596 | 0.637 | 102 | 61 | 77 | 0.68 |
| overtaking | yolox_s | fine-tuned (single_lap) | car@0.1 | 0.506 | 0.816 | 0.624 | 0.637 | 133 | 30 | 130 | 0.68 |
| overtaking | yolox_s | fine-tuned (single_lap) | car@0.5 | 0.726 | 0.472 | 0.572 | 0.637 | 77 | 86 | 29 | 0.68 |
| single_lap | yolox_l | baseline (COCO only) | car | 0.014 | 0.038 | 0.020 | 0.007 | 4 | 100 | 289 | 1.00 |
| single_lap | yolox_l | baseline (COCO only) | vehicle | 0.064 | 0.221 | 0.100 | 0.044 | 23 | 81 | 334 | 0.76 |
| single_lap | yolox_l | baseline (COCO only) | car@0.1 | 0.024 | 0.163 | 0.042 | 0.007 | 17 | 87 | 687 | 1.00 |
| single_lap | yolox_l | baseline (COCO only) | car@0.5 | 0.015 | 0.019 | 0.017 | 0.007 | 2 | 102 | 132 | 1.00 |
| single_lap | yolox_l | fine-tuned (overtaking) | car | 0.219 | 0.500 | 0.305 | 0.187 | 52 | 52 | 185 | 0.70 |
| single_lap | yolox_l | fine-tuned (overtaking) | vehicle | 0.219 | 0.500 | 0.305 | 0.187 | 52 | 52 | 185 | 0.70 |
| single_lap | yolox_l | fine-tuned (overtaking) | car@0.1 | 0.168 | 0.500 | 0.251 | 0.187 | 52 | 52 | 258 | 0.70 |
| single_lap | yolox_l | fine-tuned (overtaking) | car@0.5 | 0.251 | 0.490 | 0.332 | 0.187 | 51 | 53 | 152 | 0.70 |
| single_lap | yolox_s | baseline (COCO only) | car | 0.022 | 0.048 | 0.030 | 0.003 | 5 | 99 | 225 | 0.77 |
| single_lap | yolox_s | baseline (COCO only) | vehicle | 0.081 | 0.212 | 0.118 | 0.050 | 22 | 82 | 248 | 0.75 |
| single_lap | yolox_s | baseline (COCO only) | car@0.1 | 0.012 | 0.087 | 0.021 | 0.003 | 9 | 95 | 729 | 0.71 |
| single_lap | yolox_s | baseline (COCO only) | car@0.5 | 0.022 | 0.019 | 0.021 | 0.003 | 2 | 102 | 88 | 0.79 |
| single_lap | yolox_s | fine-tuned (overtaking) | car | 0.195 | 0.538 | 0.286 | 0.282 | 56 | 48 | 231 | 0.72 |
| single_lap | yolox_s | fine-tuned (overtaking) | vehicle | 0.195 | 0.538 | 0.286 | 0.282 | 56 | 48 | 231 | 0.72 |
| single_lap | yolox_s | fine-tuned (overtaking) | car@0.1 | 0.139 | 0.538 | 0.221 | 0.282 | 56 | 48 | 347 | 0.72 |
| single_lap | yolox_s | fine-tuned (overtaking) | car@0.5 | 0.250 | 0.538 | 0.341 | 0.282 | 56 | 48 | 168 | 0.72 |
