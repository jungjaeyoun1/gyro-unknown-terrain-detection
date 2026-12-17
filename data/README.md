# Data

The MATLAB scripts read `data/imu_runs.mat`. The recorded drives are not included in this repository.

The file holds a 1 x 27 struct array `runs`, one element per drive:

| field | content |
|---|---|
| `name` | drive name, e.g. `asp1` |
| `terrain` | terrain code (`asp`, `bipo`, `humji`, `grass`, `bodo`, `jandi`) |
| `run` | drive number within the terrain |
| `t` | N x 1 time [s], starting at 0 |
| `gyro` | N x 3 angular rate [rad/s] |
| `acc` | N x 3 linear acceleration [m/s^2] |

`matlab/s00_extract.m` builds this file from ROS 2 bags: one bag folder per drive, named `<terrain><run>`, with the topic `/vectornav/imu`.
