# REPORT.md – Image Registration: Methods & Results

## 1. Introduction

We are given a colour image $(1280 \times 720)$ and a depth image $(640 \times 576)$ captured by an Orbbec Femto Bolt RGB-D camera.  The two sensors have different resolutions and are physically offset in the device, so their pixel coordinates do not correspond.  We implement two complementary registration pipelines:

- **Depth-to-Colour (D→C)**: project and transform the depth point cloud into the colour camera frame, then sample colour values.
- **Colour-to-Depth (C→D)**: back-project colour pixels as 3-D lines-of-sight into the depth frame and use the epipolar constraint to associate colours with depth points.

---

## 2. Camera Model and Notation

### Pinhole camera model

The intrinsic camera matrix $\mathbf{K}$ encodes the focal lengths $(f_x, f_y)$ and the principal point $(c_x, c_y)$:

$$\mathbf{K} = \begin{pmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{pmatrix}$$

### Homogeneous transformation matrix

The rigid-body (SE(3)) transform from frame A to frame B is represented by a $4\times 4$ matrix:

$$\mathbf{T}_{BA} = \begin{pmatrix} \mathbf{R} & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{pmatrix}, \quad \mathbf{R} \in SO(3),\; \mathbf{t} \in \mathbb{R}^3$$

$\mathbf{T}_{cd}$ maps points from the **colour** optical frame to the **depth** optical frame.  Its inverse $\mathbf{T}_{dc} = \mathbf{T}_{cd}^{-1}$ maps depth → colour.

---

## 3. Task 2 – Depth-to-Colour Registration

### 3.1 Back-projection (Task 2.1)

Given pixel $(u, v)$ and depth $z$ (in metres), the 3-D point in the camera optical frame is:

$$\begin{pmatrix} X \\ Y \\ Z \end{pmatrix} = z \cdot \mathbf{K}^{-1} \begin{pmatrix} u \\ v \\ 1 \end{pmatrix} = \begin{pmatrix} (u - c_x)\,z / f_x \\ (v - c_y)\,z / f_y \\ z \end{pmatrix}$$

**Distortion correction**: We first undistort the depth image using `cv2.undistort` with the 8-coefficient rational model $(k_1, k_2, p_1, p_2, k_3, k_4, k_5, k_6)$.  After undistortion, the image conforms to the ideal pinhole model and the equation above is exact.

**Implementation**: We create a $(H, W)$ pixel grid with `np.arange` and `np.meshgrid`, append a homogeneous coordinate 1 using `np.stack`, and compute $\mathbf{K}^{-1} \cdot [u, v, 1]^\top$ as a single NumPy matrix multiplication over all pixels simultaneously.  Multiplying by $z$ then gives the 3-D points.

**Structured vs. unstructured point clouds**

| | Structured $(H\times W\times 3)$ | Unstructured $(N\times 3)$ |
|---|---|---|
| Topology | Preserved (2-D grid) | Lost |
| Memory | Higher (includes NaN slots) | Compact |
| Indexing | O(1) lookup by pixel $(u,v)$ | Requires search |
| Use here | ✓ Preferred | — |

We return a **structured** point cloud because the 2-D layout lets us directly index colour pixels at the projected coordinates (Task 2.5), which is the key operation for registration.  Invalid pixels are marked with `NaN` and excluded from all computations.

### 3.2 Projection (Task 2.2)

Given a 3-D point $\mathbf{P} = (X, Y, Z)^\top$ in the camera frame, its 2-D image coordinate is:

$$\lambda \begin{pmatrix} u \\ v \\ 1 \end{pmatrix} = \mathbf{K} \begin{pmatrix} X \\ Y \\ Z \end{pmatrix}, \quad \lambda = Z$$

Explicitly:

$$u = f_x \frac{X}{Z} + c_x, \quad v = f_y \frac{Y}{Z} + c_y$$

Implemented as $\mathbf{K} \cdot \mathbf{P}$ divided by the third component (the depth $Z$), applied to the whole cloud in one NumPy operation.

### 3.3 Rigid-body transformation (Task 2.3)

A 3-D point $\mathbf{P}$ is expressed in homogeneous coordinates as $\tilde{\mathbf{P}} = (X, Y, Z, 1)^\top$.  The transformed point is:

$$\tilde{\mathbf{P}}' = \mathbf{T} \cdot \tilde{\mathbf{P}}$$

In code: `pts_out = (T @ pts_h.T).T` using NumPy's `@` operator, applied over all $N$ points at once.

### 3.4 Depth-to-Colour registration pipeline (Task 2.5)

1. Back-project depth image → $\mathbf{P}^d$ (structured cloud in depth frame).
2. Transform to colour frame: $\mathbf{P}^c = \mathbf{T}_{dc} \cdot \mathbf{P}^d$, where $\mathbf{T}_{dc} = \mathbf{T}_{cd}^{-1}$.
3. Project $\mathbf{P}^c$ onto the colour image → pixel coordinates $(u_c, v_c)$.
4. Sample `colour_rgb[v_c, u_c]` at valid, in-bounds coordinates.

The registered output is a colour image with the same resolution as the depth image.  At object edges the colour and depth data may be slightly misaligned because the two cameras see slightly different occlusions (the parallax problem); this is visible as colour "bleed" at sharp edges.

**Intermediate results** are saved to `output_depth_pointcloud.png`, `output_d2c_registration.png`, and `output_d2c_coloured_cloud.png`.

---

## 4. Task 3 – Colour-to-Depth Registration

### 4.1 Back-projection to lines-of-sight (Task 3.1)

Because the depth of a colour pixel is unknown, back-projecting a colour pixel gives a **ray** (line-of-sight, LoS), not a single 3-D point.  Each ray originates at the colour camera optical centre and passes through the pixel:

$$\mathbf{L}(t) = \mathbf{o} + t\,\hat{\mathbf{d}}, \quad t > 0$$

where $\mathbf{o} = \mathbf{0}$ (optical centre) and the unit direction:

$$\hat{\mathbf{d}} = \frac{\mathbf{K}_c^{-1} \begin{pmatrix} u \\ v \\ 1 \end{pmatrix}}{\left\|\mathbf{K}_c^{-1} \begin{pmatrix} u \\ v \\ 1 \end{pmatrix}\right\|}$$

**Representation**: We use a **half-open segment** (origin + direction vector) rather than a closed segment (start + end), because:
- The direction vector transforms correctly under rotation only, without needing to recompute an end point.
- Arbitrary depths can be evaluated lazily as $t \cdot \hat{\mathbf{d}}$.
- It is the natural mathematical form for ray-casting and distance computations.

### 4.2 Transforming lines (Task 3.2)

For a line defined by $(\mathbf{o}, \mathbf{d})$ and a transform $\mathbf{T} = (\mathbf{R}, \mathbf{t})$:

- **Origin** (a point): $\mathbf{o}' = \mathbf{R}\mathbf{o} + \mathbf{t}$  — full homogeneous transform.
- **Direction** (a free vector): $\mathbf{d}' = \mathbf{R}\mathbf{d}$  — rotation only, no translation.

Translation does not affect free vectors because they encode orientation, not position.

### 4.3 Line-point distance and epipolar constraint (Task 3.3)

The perpendicular distance from a 3-D point $\mathbf{P}$ to a line $\mathbf{L}(t) = \mathbf{o} + t\hat{\mathbf{d}}$ is:

$$\text{dist}(\mathbf{P}, \mathbf{L}) = \left\|(\mathbf{P} - \mathbf{o}) \times \hat{\mathbf{d}}\right\|$$

This is the magnitude of the component of $(\mathbf{P} - \mathbf{o})$ perpendicular to $\hat{\mathbf{d}}$.

**Epipolar line constraint**

The *epipolar line* of a depth point $\mathbf{P}^d$ in the colour image is the projection of the 3-D ray joining the depth camera optical centre to $\mathbf{P}^d$.  All colour pixels whose LoS could possibly intersect $\mathbf{P}^d$ must lie on (or very near) this epipolar line.

We exploit this by projecting each depth 3-D point back onto the colour image, finding the nearest colour pixels in a small window $(2r+1)^2$ around the projection, and computing the line-point distance only for those pairs.  This reduces complexity from $O(N_c \times N_d)$ (naive) to approximately $O(N_d \times (2r+1)^2)$, a reduction of $N_c / (2r+1)^2 \approx 18{,}400\times$ for $r=2$.

### 4.4 Colour-to-Depth registration pipeline (Task 3.4)

1. Back-project colour pixels → LoS rays $(\mathbf{o}^c, \hat{\mathbf{d}}^c)$ in colour frame.
2. Transform rays to depth frame: $(\mathbf{o}^d, \hat{\mathbf{d}}^d) = \mathbf{T}_{cd} \circ (\mathbf{o}^c, \hat{\mathbf{d}}^c)$.
3. Back-project depth image → $\mathbf{P}^d$ in depth frame.
4. For each valid depth point $\mathbf{P}^d_i$:
   a. Project $\mathbf{P}^d_i$ into colour image → candidate pixel $(u^*, v^*)$.
   b. Search a $(2r+1) \times (2r+1)$ window and find the LoS with minimum $\text{dist}(\mathbf{P}^d_i, \mathbf{L}^d_j)$.
   c. If $\text{dist} < \tau$, assign `colour_rgb[v*, u*]` to depth pixel $i$.

Intermediate results are saved to `output_comparison.png` and `output_c2d_coloured_cloud.png`.

---

## 5. Task 4 – Discussion

### Differences between D→C and C→D

Both methods produce a coloured point cloud in different reference frames:

| Property | D→C | C→D |
|---|---|---|
| Output frame | Colour camera frame | Depth camera frame |
| Resolution of colour | Limited by depth resolution | Limited by depth resolution |
| Colour accuracy at edges | May "bleed" across depth edges | Geometrically more principled |
| Computational cost | $O(H_d \times W_d)$ – very fast | $O(N_d \times k)$ – slower |

**What causes the difference?**

The D→C approach is straightforward point projection.  It is fast but can produce colour bleed at object edges: when a depth point lies just in front of a background, it may project onto a colour pixel belonging to the background (due to the parallax between the two cameras), resulting in an incorrect colour assignment.

The C→D approach uses the 3-D geometry (line-point distance) to assign colours.  It is more robust to the parallax problem in principle, because it explicitly checks whether a LoS ray passes near a depth point in 3-D space rather than relying on a 2-D projection.  However, it is more sensitive to the threshold parameter $\tau$ and to depth noise.

**When to use which approach:**

- Use **D→C** when speed matters and slight colour bleed at edges is acceptable.  It is the standard approach in real-time RGB-D applications (e.g., SLAM, AR).
- Use **C→D** when geometric accuracy at boundaries is critical (e.g., object segmentation, robotics pick-and-place), or when you need the result in the depth camera frame for downstream processing.

---

## 6. Bonus – Benchmark

The naive approach computes line-point distances for *all* pairs of colour rays and depth points: $O(N_c \times N_d)$.  For our images this is approximately $921{,}600 \times 200{,}000 \approx 1.8 \times 10^{11}$ operations – completely infeasible.

The epipolar-constrained approach limits the search to a $(2r+1)^2$ window per depth point, reducing this to $O(N_d \times 25)$ for $r = 2$.  The benchmark function `benchmark_naive_vs_epipolar` measures the wall-clock time of both approaches on a random 300-point subset.

---

## 7. Contributions

*(To be filled in by the group)*

| Student | Tasks |
|---|---|
| Student A | Tasks 2.1–2.4, REPORT.md §3 |
| Student B | Tasks 2.5, 3.1–3.4, REPORT.md §4–6 |
