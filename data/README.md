# NASA C-MAPSS Turbofan Engine Degradation Dataset (FD001)

This directory contains the turbofan degradation simulation dataset used by AeroGuard.

## Files
- `train_FD001.txt`: Run-to-failure operational history for 100 turbofan engines (20,631 records).
- `test_FD001.txt`: Operational trajectories ending prior to failure for 100 test engines (13,096 records).
- `RUL_FD001.txt`: True Remaining Useful Life (RUL) values for the final observed cycle of each test engine (100 values).

## Schema (26 Columns)
1. `engine_id` (Unit number)
2. `cycle` (Time in operational cycles)
3. `setting_1` (Operational setting 1)
4. `setting_2` (Operational setting 2)
5. `setting_3` (Operational setting 3)
6-26. `sensor_1` through `sensor_21` (Continuous sensor measurements)

## Operating Conditions (FD001)
- Sea level conditions (single operating regime).
- Fault mode: High-Pressure Compressor (HPC) degradation.

## Sourcing
The data can be placed directly here or downloaded automatically via `kagglehub.dataset_download("behrad3d/nasa-cmaps")`.
