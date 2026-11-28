## Table S19. The stain ladder for the occlusion and integrated gradient families

The design of the CAM ladder (Table S17) repeated on the identical external frame: five levels of haematoxylin and eosin imbalance, ten checkpoints, 200 patches per level and the same fill. The random arm is dropped because only the two deletion arms enter the separation index. Accuracy is common to the two families because it depends on the classifier and the level, not on the map.

| Family | delta | accuracy | base probability | deletion, lowest first | deletion, highest first | P |
|---|---|---|---|---|---|---|
| occlusion | -0.60 | 0.530 | 0.777 | 0.426 | 0.270 | 0.157 |
| occlusion | -0.30 | 0.813 | 0.863 | 0.560 | 0.403 | 0.157 |
| occlusion | +0.00 | 0.901 | 0.909 | 0.673 | 0.550 | 0.124 |
| occlusion | +0.30 | 0.739 | 0.845 | 0.645 | 0.432 | 0.213 |
| occlusion | +0.60 | 0.374 | 0.792 | 0.559 | 0.341 | 0.218 |
| ig | -0.60 | 0.530 | 0.777 | 0.351 | 0.220 | 0.132 |
| ig | -0.30 | 0.813 | 0.863 | 0.459 | 0.334 | 0.124 |
| ig | +0.00 | 0.901 | 0.909 | 0.595 | 0.473 | 0.122 |
| ig | +0.30 | 0.739 | 0.845 | 0.546 | 0.406 | 0.141 |
| ig | +0.60 | 0.374 | 0.792 | 0.472 | 0.327 | 0.145 |

Rank correlation of P against absolute imbalance, one value per checkpoint:
- occlusion: mean rho +0.48, positive at 9 of 10, span 0.124 to 0.218
- ig: mean rho +0.27, positive at 5 of 10, span 0.122 to 0.145
