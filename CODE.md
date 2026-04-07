# CODE.md – How to Run the Solution

## Requirements

Install Python 3.9+ and the following packages:

```bash
pip install numpy opencv-python matplotlib pyyaml
```

## Project Structure

```
assignment/
├── solution.py                          # main implementation (all tasks)
├── params.yaml                          # camera intrinsics & Tcd
├── Tcd.csv                              # 4×4 transformation matrix
├── colour_20251202_143754_797313_0.jpg  # colour image (1280×720, RGB)
├── depth_20251202_143754_797313_0.png   # depth image  (640×576, uint16)
├── read_data.py                         # provided starter script
├── CODE.md                              # this file
└── REPORT.md                            # methods & results
```

## Running the Solution

From the project root directory:

```bash
python solution.py
```

All input files must be in the **same directory** as `solution.py`.  
No absolute or hardcoded paths are used.

## Expected Output

The script prints progress information to stdout and saves the following PNG files:

| File | Description |
|---|---|
| `output_depth_pointcloud.png` | 3-D scatter plot of the depth point cloud (depth frame) |
| `output_d2c_registration.png` | Side-by-side: colour, depth, and D→C registered colour |
| `output_d2c_coloured_cloud.png` | Coloured 3-D point cloud in the colour camera frame |
| `output_comparison.png` | Side-by-side comparison: D→C vs. C→D registered colour |
| `output_c2d_coloured_cloud.png` | Coloured 3-D point cloud in the depth camera frame (C→D) |

After saving all figures, the script calls `plt.show()` to display them interactively.

## Key Functions

| Function | Task | Description |
|---|---|---|
| `depth_to_pointcloud` | 2.1 | Back-project depth image → structured (H,W,3) point cloud |
| `project_points` | 2.2 | Project 3-D points → 2-D pixel coords |
| `transform_pointcloud` | 2.3 | Apply homogeneous transform T to a point cloud |
| `visualise_pointcloud` | 2.4 | 3-D scatter plot with coordinate frame axes |
| `depth_to_colour_registration` | 2.5 | Register depth to colour camera frame |
| `colour_to_los` | 3.1 | Back-project colour pixels → LoS rays |
| `transform_lines` | 3.2 | Transform LoS rays between frames |
| `line_point_distance_naive` | 3.3 | Naive O(N_l × N_p) line-point distance |
| `line_point_distance_epipolar` | 3.3 | Epipolar-constrained optimised variant |
| `colour_to_depth_registration` | 3.4 | Register colour to depth frame (epipolar) |
| `benchmark_naive_vs_epipolar` | Bonus | Measure and compare runtimes |

## Modifying Thresholds

The C→D registration uses a `threshold` parameter (default `0.007` m) in
`colour_to_depth_registration`.  Increase it to assign colour to more points
at the cost of accuracy; decrease it for stricter matching.
