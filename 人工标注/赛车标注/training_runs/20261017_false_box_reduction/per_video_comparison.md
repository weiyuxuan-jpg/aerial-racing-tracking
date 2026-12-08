| video | model | variant | thr | P | R | F1 | AP | FN | FP | dup | IoU | ΔP | ΔR | ΔF1 | ΔAP | ΔFP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shot01 | mv_lovo_shot01 | baseline | 0.30 | 0.335 | 0.832 | 0.478 | 0.551 | 78 | 765 | 69 | 0.591 |  |  |  |  |  |
| shot01 | mv_lovo_shot01 | V1 contained | 0.30 | 0.344 | 0.832 | 0.486 | 0.552 | 78 | 737 | 46 | 0.591 | +0.009 | +0.000 | +0.008 | +0.001 | -28 |
| shot01 | mv_lovo_shot01 | V3 inner-CV threshold | 0.60 | 0.419 | 0.806 | 0.551 | 0.551 | 90 | 519 | 22 | 0.59 | +0.084 | -0.026 | +0.073 | +0.000 | -246 |
| shot01 | mv_lovo_shot01 | V1+V3 (supplement) | 0.55 | 0.41 | 0.815 | 0.545 | 0.552 | 86 | 545 | 13 | 0.59 | +0.075 | -0.017 | +0.067 | +0.001 | -220 |
| shot01 | mv_venue_ims_out | baseline | 0.30 | 0.434 | 0.756 | 0.552 | 0.653 | 113 | 457 | 44 | 0.599 |  |  |  |  |  |
| shot01 | mv_venue_ims_out | V1 contained | 0.30 | 0.449 | 0.756 | 0.563 | 0.654 | 113 | 431 | 30 | 0.599 | +0.015 | +0.000 | +0.011 | +0.001 | -26 |
| shot01 | mv_venue_ims_out | V3 inner-CV threshold | 0.45 | 0.484 | 0.731 | 0.582 | 0.653 | 125 | 361 | 35 | 0.601 | +0.050 | -0.025 | +0.030 | +0.000 | -96 |
| shot01 | mv_venue_ims_out | V1+V3 (supplement) | 0.40 | 0.483 | 0.744 | 0.586 | 0.654 | 119 | 369 | 25 | 0.601 | +0.049 | -0.012 | +0.034 | +0.001 | -88 |
| single_lap | mv_lovo_single_lap | baseline | 0.30 | 0.123 | 0.577 | 0.203 | 0.315 | 44 | 427 | 62 | 0.705 |  |  |  |  |  |
| single_lap | mv_lovo_single_lap | V1 contained | 0.30 | 0.138 | 0.577 | 0.222 | 0.327 | 44 | 376 | 22 | 0.705 | +0.015 | +0.000 | +0.019 | +0.012 | -51 |
| single_lap | mv_lovo_single_lap | V3 inner-CV threshold | 0.65 | 0.322 | 0.567 | 0.411 | 0.315 | 45 | 124 | 42 | 0.708 | +0.199 | -0.010 | +0.208 | +0.000 | -303 |
| single_lap | mv_lovo_single_lap | V1+V3 (supplement) | 0.60 | 0.309 | 0.567 | 0.4 | 0.327 | 45 | 132 | 20 | 0.708 | +0.186 | -0.010 | +0.197 | +0.012 | -295 |
| overtaking | mv_lovo_overtaking | baseline | 0.30 | 0.498 | 0.994 | 0.664 | 0.881 | 1 | 163 | 154 | 0.792 |  |  |  |  |  |
| overtaking | mv_lovo_overtaking | V1 contained | 0.30 | 0.648 | 0.994 | 0.785 | 0.906 | 1 | 88 | 81 | 0.792 | +0.150 | +0.000 | +0.121 | +0.025 | -75 |
| overtaking | mv_lovo_overtaking | V3 inner-CV threshold | 0.40 | 0.544 | 0.994 | 0.703 | 0.881 | 1 | 136 | 133 | 0.792 | +0.046 | +0.000 | +0.039 | +0.000 | -27 |
| overtaking | mv_lovo_overtaking | V1+V3 (supplement) | 0.40 | 0.678 | 0.994 | 0.806 | 0.906 | 1 | 77 | 74 | 0.792 | +0.180 | +0.000 | +0.142 | +0.025 | -86 |
| hua2 | mv_lovo_hua2 | baseline | 0.30 | 0.566 | 0.976 | 0.717 | 0.964 | 20 | 628 | 119 | 0.828 |  |  |  |  |  |
| hua2 | mv_lovo_hua2 | V1 contained | 0.30 | 0.582 | 0.974 | 0.728 | 0.965 | 22 | 588 | 80 | 0.828 | +0.016 | -0.002 | +0.011 | +0.001 | -40 |
| hua2 | mv_lovo_hua2 | V3 inner-CV threshold | 0.40 | 0.694 | 0.964 | 0.807 | 0.964 | 30 | 357 | 70 | 0.828 | +0.128 | -0.012 | +0.090 | +0.000 | -271 |
| hua2 | mv_lovo_hua2 | V1+V3 (supplement) | 0.40 | 0.711 | 0.962 | 0.817 | 0.965 | 32 | 329 | 40 | 0.828 | +0.145 | -0.014 | +0.100 | +0.001 | -299 |
| hua2 | mv_lovo_hua2_norot | baseline | 0.30 | 0.686 | 0.823 | 0.748 | 0.847 | 149 | 316 | 48 | 0.828 |  |  |  |  |  |
| hua2 | mv_lovo_hua2_norot | V1 contained | 0.30 | 0.71 | 0.823 | 0.762 | 0.858 | 149 | 282 | 15 | 0.828 | +0.024 | +0.000 | +0.014 | +0.011 | -34 |
| hua2 | mv_lovo_hua2_norot | V3 inner-CV threshold | no inner models (control run) | | | | | | | | | | | | | |
| hua2 | mv_lovo_hua2_norot | V1+V3 (supplement) | no inner models (control run) | | | | | | | | | | | | | |
| hua3 | mv_lovo_hua3 | baseline | 0.30 | 0.777 | 0.842 | 0.809 | 0.86 | 53 | 81 | 32 | 0.838 |  |  |  |  |  |
| hua3 | mv_lovo_hua3 | V1 contained | 0.30 | 0.82 | 0.842 | 0.831 | 0.867 | 53 | 62 | 15 | 0.838 | +0.043 | +0.000 | +0.022 | +0.007 | -19 |
| hua3 | mv_lovo_hua3 | V3 inner-CV threshold | 0.55 | 0.886 | 0.741 | 0.807 | 0.86 | 87 | 32 | 7 | 0.845 | +0.109 | -0.101 | -0.002 | +0.000 | -49 |
| hua3 | mv_lovo_hua3 | V1+V3 (supplement) | 0.50 | 0.884 | 0.774 | 0.825 | 0.867 | 76 | 34 | 4 | 0.844 | +0.107 | -0.068 | +0.016 | +0.007 | -47 |
| hua3 | mv_venue_ims_out | baseline | 0.30 | 0.704 | 0.812 | 0.754 | 0.82 | 63 | 115 | 66 | 0.854 |  |  |  |  |  |
| hua3 | mv_venue_ims_out | V1 contained | 0.30 | 0.734 | 0.812 | 0.771 | 0.823 | 63 | 99 | 50 | 0.854 | +0.030 | +0.000 | +0.017 | +0.003 | -16 |
| hua3 | mv_venue_ims_out | V3 inner-CV threshold | 0.45 | 0.759 | 0.78 | 0.769 | 0.82 | 74 | 83 | 43 | 0.857 | +0.055 | -0.032 | +0.015 | +0.000 | -32 |
| hua3 | mv_venue_ims_out | V1+V3 (supplement) | 0.40 | 0.765 | 0.795 | 0.78 | 0.823 | 69 | 82 | 39 | 0.855 | +0.061 | -0.017 | +0.026 | +0.003 | -33 |
| truck | mv_final | baseline | 0.30 | 0.575 | 0.615 | 0.594 | 0.565 | 77 | 91 | 10 | 0.871 |  |  |  |  |  |
| truck | mv_final | V1 contained | 0.30 | 0.606 | 0.615 | 0.61 | 0.574 | 77 | 80 | 1 | 0.871 | +0.031 | +0.000 | +0.016 | +0.009 | -11 |
| truck | mv_final | V3 inner-CV threshold | 0.60 | 0.709 | 0.525 | 0.603 | 0.565 | 95 | 43 | 4 | 0.882 | +0.134 | -0.090 | +0.009 | +0.000 | -48 |
| truck | mv_final | V1+V3 (supplement) | 0.55 | 0.697 | 0.54 | 0.608 | 0.574 | 92 | 47 | 1 | 0.879 | +0.122 | -0.075 | +0.014 | +0.009 | -44 |

| outer fold | merge | inner videos | chosen threshold | inner mean F1 (chosen / 0.3) |
|---|---|---|---|---|
| lovo_shot01 | nms | single_lap,overtaking,hua2,hua3 | 0.60 | 0.687 / 0.574 |
| lovo_shot01 | contained | single_lap,overtaking,hua2,hua3 | 0.55 | 0.711 / 0.633 |
| lovo_single_lap | nms | shot01,overtaking,hua2,hua3 | 0.65 | 0.803 / 0.665 |
| lovo_single_lap | contained | shot01,overtaking,hua2,hua3 | 0.60 | 0.835 / 0.731 |
| lovo_overtaking | nms | shot01,single_lap,hua2,hua3 | 0.40 | 0.605 / 0.588 |
| lovo_overtaking | contained | shot01,single_lap,hua2,hua3 | 0.40 | 0.616 / 0.6 |
| lovo_hua2 | nms | shot01,single_lap,overtaking,hua3 | 0.40 | 0.604 / 0.579 |
| lovo_hua2 | contained | shot01,single_lap,overtaking,hua3 | 0.40 | 0.635 / 0.613 |
| lovo_hua3 | nms | shot01,single_lap,overtaking,hua2 | 0.55 | 0.645 / 0.552 |
| lovo_hua3 | contained | shot01,single_lap,overtaking,hua2 | 0.50 | 0.694 / 0.622 |
| venue_ims_out | nms | single_lap,overtaking,hua2 | 0.45 | 0.628 / 0.603 |
| venue_ims_out | contained | single_lap,overtaking,hua2 | 0.40 | 0.68 / 0.657 |
| final | nms | shot01,single_lap,overtaking,hua2,hua3 | 0.60 | 0.67 / 0.574 |
| final | contained | shot01,single_lap,overtaking,hua2,hua3 | 0.55 | 0.687 / 0.611 |
