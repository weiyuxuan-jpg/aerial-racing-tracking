| video | model | trained on | P | R | F1 | AP | FN | FP | dup | IoU | s/frame* | P / F1 / FP, contained 0.8 | in-area P / R (FP) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shot01 | official YOLOX-S | COCO only | 0.199 | 0.209 | 0.204 | 0.109 | 367 | 390 | 1 | 0.618 | 5.07 | 0.203 / 0.206 / 380 | 0.836 / 0.209 (19) |
| shot01 | previous fine-tune (final S) | single_lap+overtaking | 0.456 | 0.584 | 0.512 | 0.394 | 193 | 323 | 12 | 0.596 | 5.26 | 0.456 / 0.511 / 322 | 0.745 / 0.584 (93) |
| shot01 | multi-view lovo_shot01 | single_lap+overtaking+hua2+hua3 (hua3 same venue) | 0.335 | 0.832 | 0.478 | 0.551 | 78 | 765 | 69 | 0.591 | 6.57 | 0.344 / 0.486 / 737 | 0.674 / 0.832 (187) |
| shot01 | multi-view venue_ims_out | single_lap+overtaking+hua2 | 0.434 | 0.756 | 0.552 | 0.653 | 113 | 457 | 44 | 0.599 | 5.37 | 0.449 / 0.563 / 431 | 0.702 / 0.756 (149) |
| single_lap | official YOLOX-S | COCO only | 0.022 | 0.048 | 0.03 | 0.003 | 99 | 225 | 1 | 0.771 | 1.53 | 0.023 / 0.031 / 215 |  |
| single_lap | previous fine-tune (fold2 S) | overtaking | 0.195 | 0.538 | 0.286 | 0.282 | 48 | 231 | 62 | 0.724 | 11.00 | 0.251 / 0.343 / 167 |  |
| single_lap | multi-view lovo_single_lap | shot01+overtaking+hua2+hua3 | 0.123 | 0.577 | 0.203 | 0.315 | 44 | 427 | 62 | 0.705 | 3.59 | 0.138 / 0.222 / 376 |  |
| overtaking | official YOLOX-S | COCO only | 0.588 | 0.883 | 0.706 | 0.74 | 19 | 101 | 94 | 0.833 | 1.74 | 0.727 / 0.798 / 54 |  |
| overtaking | previous fine-tune (fold1 S) | single_lap | 0.57 | 0.626 | 0.596 | 0.637 | 61 | 77 | 65 | 0.683 | 10.75 | 0.637 / 0.632 / 58 |  |
| overtaking | multi-view lovo_overtaking | shot01+single_lap+hua2+hua3 | 0.498 | 0.994 | 0.664 | 0.881 | 1 | 163 | 154 | 0.792 | 3.88 | 0.648 / 0.785 / 88 |  |
| hua2 | official YOLOX-S | COCO only | 0.621 | 0.152 | 0.245 | 0.249 | 712 | 78 | 0 | 0.832 | 12.13 | 0.621 / 0.245 / 78 | 0.985 / 0.152 (2) (provisional) |
| hua2 | previous fine-tune (final S) | single_lap+overtaking | 0.683 | 0.982 | 0.806 | 0.962 | 15 | 383 | 18 | 0.848 | 8.45 | 0.695 / 0.814 / 362 | 0.973 / 0.982 (23) (provisional) |
| hua2 | multi-view lovo_hua2 | shot01+single_lap+overtaking+hua3 (no top-down video) | 0.566 | 0.976 | 0.717 | 0.964 | 20 | 628 | 119 | 0.828 | 12.10 | 0.582 / 0.728 / 588 | 0.718 / 0.976 (322) (provisional) |
| hua2 | multi-view lovo_hua2, NO rotation | same, without rotation augmentation | 0.686 | 0.823 | 0.748 | 0.847 | 149 | 316 | 48 | 0.828 | 2.97 | 0.71 / 0.762 / 282 | 0.899 / 0.823 (78) (provisional) |
| hua3 | official YOLOX-S | COCO only | 0.313 | 0.929 | 0.468 | 0.562 | 24 | 686 | 21 | 0.904 | 3.12 | 0.326 / 0.483 / 644 | 0.714 / 0.929 (125) (provisional) |
| hua3 | previous fine-tune (final S) | single_lap+overtaking | 0.71 | 0.714 | 0.712 | 0.714 | 96 | 98 | 4 | 0.854 | 4.52 | 0.721 / 0.717 / 93 | 0.842 / 0.714 (45) (provisional) |
| hua3 | multi-view lovo_hua3 | shot01+single_lap+overtaking+hua2 (shot01 same venue) | 0.777 | 0.842 | 0.809 | 0.86 | 53 | 81 | 32 | 0.838 | 6.31 | 0.82 / 0.831 / 62 | 0.83 / 0.842 (58) (provisional) |
| hua3 | multi-view venue_ims_out | single_lap+overtaking+hua2 | 0.704 | 0.812 | 0.754 | 0.82 | 63 | 115 | 66 | 0.854 | 5.41 | 0.734 / 0.771 / 99 | 0.734 / 0.812 (99) (provisional) |
| truck | official YOLOX-S | COCO only | 0.201 | 0.92 | 0.33 | 0.328 | 16 | 731 | 49 | 0.789 | 0.56 | 0.209 / 0.34 / 698 |  |
| truck | previous fine-tune (final S) | single_lap+overtaking | 0.451 | 0.685 | 0.544 | 0.513 | 63 | 167 | 6 | 0.865 | 0.60 | 0.461 / 0.551 / 160 |  |
| truck | multi-view final | all five race-car videos (no trucks) | 0.575 | 0.615 | 0.594 | 0.565 | 77 | 91 | 10 | 0.871 | 1.09 | 0.606 / 0.61 / 80 |  |

*s/frame was measured while other jobs shared the machine: not a speed comparison (see timing/ for the clean run).
