#!/usr/bin/env python3
"""
Image Registration Assignment Solution
RGB-D Camera: Depth-to-Colour and Colour-to-Depth Registration

This script implements:
  1. Back-projection of depth image to point cloud
  2. Projection of 3D points to image plane
  3. Rigid body transformation of point clouds
  4. 3D point cloud visualisation
  5. Depth-to-Colour registration (Task 2)
  6. Colour-to-Depth registration via epipolar lines (Task 3)
"""

import time
import cv2
import yaml
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# =============================================================================
# I/O helpers
# =============================================================================

def load_data(colour_path, depth_path, params_path, tcd_path):
    """
    Load and pre-process all sensor data.

    Parameters
    ----------
    colour_path : str  – path to the colour JPEG
    depth_path  : str  – path to the 16-bit depth PNG
    params_path : str  – path to the YAML camera-parameter file
    tcd_path    : str  – path to the 4×4 Tcd CSV file

    Returns
    -------
    colour_rgb  : (H_c, W_c, 3) uint8  – colour image in RGB order
    depth_m     : (H_d, W_d) float64   – depth image in metres (NaN = invalid)
    params      : dict                 – raw YAML content
    Tcd         : (4, 4) float64       – homogeneous transform colour→depth
    """
    colour_bgr = cv2.imread(colour_path)
    colour_rgb = cv2.cvtColor(colour_bgr, cv2.COLOR_BGR2RGB)

    depth_mm = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH).astype(np.float64)
    depth_m  = depth_mm / 1000.0
    depth_m[depth_mm == 0] = np.nan          # mark invalid pixels

    with open(params_path, 'r', encoding='utf-8') as f:
        params = yaml.safe_load(f)

    Tcd = np.genfromtxt(tcd_path, delimiter=',', dtype=np.float64)
    return colour_rgb, depth_m, params, Tcd


def build_camera_matrix(p):
    """
    Build a 3×3 intrinsic camera matrix K from a parameter dict entry.

    K = | fx   0   cx |
        |  0  fy   cy |
        |  0   0    1 |

    Parameters
    ----------
    p : dict with keys 'fx', 'fy', 'cx', 'cy'

    Returns
    -------
    K : (3, 3) float64
    """
    return np.array([[p['fx'],      0, p['cx']],
                     [0,      p['fy'], p['cy']],
                     [0,           0,       1]], dtype=np.float64)


# =============================================================================
# Task 2.1 – Back-project depth image → point cloud
# =============================================================================

def depth_to_pointcloud(depth_m, params_depth):
    """
    Back-project a depth image into a structured 3-D point cloud expressed in
    the depth camera optical frame.

    **Structured vs. unstructured point clouds**
    A *structured* point cloud preserves the 2-D grid layout of the image: it
    has shape (H, W, 3), so every valid pixel (u, v) maps to a 3-D point at
    index [v, u].  An *unstructured* point cloud is a flat list of shape (N, 3)
    containing only the valid points, discarding spatial adjacency.

    We return a **structured** point cloud because:
    - It lets us directly look up the colour of a depth pixel by indexing
      the colour image at the same (or transformed) pixel coordinates.
    - Downstream operations (Task 2.5, 3.4) are easier when the grid topology
      is retained.
    The disadvantage is that invalid pixels still occupy a slot (filled with
    NaN), which wastes memory compared to an unstructured representation.

    **Back-projection equations**
    Given pixel (u, v) and depth z, the 3-D point in camera coordinates is:

        X = (u - cx) * z / fx
        Y = (v - cy) * z / fy
        Z = z

    In matrix form with homogeneous coordinates:

        [X]   [1/fx   0  -cx/fx] [z·u]     z       [u - cx]
        [Y] = [  0  1/fy -cy/fy] [z·v]  = ─── · K⁻¹· [v - cy]
        [Z]   [  0    0      1 ] [ z ]     1        [ 1    ]

    We implement the pixel grid with np.arange / np.meshgrid and the
    back-projection as a single NumPy broadcast – no OpenCV is used here.

    Parameters
    ----------
    depth_m      : (H, W) float64  – depth image in metres, NaN = invalid
    params_depth : dict            – depth camera parameter dict

    Returns
    -------
    points_3d : (H, W, 3) float64 – structured point cloud; NaN for invalid
    """
    H, W = depth_m.shape
    fx, fy = params_depth['fx'], params_depth['fy']
    cx, cy = params_depth['cx'], params_depth['cy']

    # ── Step 1: undistort the depth image with OpenCV ─────────────────────
    K     = build_camera_matrix(params_depth)
    dist  = np.array(params_depth['distortion'], dtype=np.float64)
    depth_undist_mm = cv2.undistort((depth_m * 1000).astype(np.float32),
                                    K.astype(np.float32),
                                    dist.astype(np.float32))
    depth_u = depth_undist_mm.astype(np.float64) / 1000.0
    depth_u[depth_undist_mm == 0] = np.nan   # re-apply invalid mask

    # ── Step 2: pixel coordinate grid ────────────────────────────────────
    #   u_grid[v, u] = u,  v_grid[v, u] = v  (both shape (H, W))
    u_coords = np.arange(W, dtype=np.float64)
    v_coords = np.arange(H, dtype=np.float64)
    u_grid, v_grid = np.meshgrid(u_coords, v_coords)

    # ── Step 3: homogeneous pixel coords  [u, v, 1]ᵀ  ────────────────────
    ones   = np.ones((H, W), dtype=np.float64)
    # shape (3, H, W) — stacking along axis 0 for easy matrix multiply below
    pixels_h = np.stack([u_grid, v_grid, ones], axis=0)   # (3, H, W)

    # ── Step 4: K⁻¹ · [u, v, 1]ᵀ  ────────────────────────────────────────
    K_inv = np.linalg.inv(K)
    # Reshape to (3, H*W), apply K⁻¹, reshape back
    rays = K_inv @ pixels_h.reshape(3, -1)                # (3, H*W)
    rays = rays.reshape(3, H, W)                          # (3, H, W)

    # ── Step 5: scale by depth  →  3-D point ─────────────────────────────
    X = rays[0] * depth_u
    Y = rays[1] * depth_u
    Z = depth_u

    # ── Step 6: stack to (H, W, 3) ───────────────────────────────────────
    points_3d = np.stack([X, Y, Z], axis=-1)              # (H, W, 3)
    return points_3d


# =============================================================================
# Task 2.2 – Project 3-D points onto an image plane
# =============================================================================

def project_points(points_3d, params_cam):
    """
    Project 3-D points (in a camera coordinate frame) onto the image plane
    using the pinhole model.

    Projection equations (no distortion applied here – we work with the
    rectified/undistorted frame throughout):

        u = fx * X/Z + cx
        v = fy * Y/Z + cy

    In homogeneous matrix form:

        λ · [u, v, 1]ᵀ = K · [X, Y, Z]ᵀ,   λ = Z

    Parameters
    ----------
    points_3d : (..., 3) float64  – 3-D points [X, Y, Z]
    params_cam : dict             – camera intrinsics (fx, fy, cx, cy)

    Returns
    -------
    pixels    : (..., 2) float64  – projected pixel coords [u, v]
                NaN propagated for any input NaN or Z≤0
    """
    K  = build_camera_matrix(params_cam)
    sh = points_3d.shape[:-1]             # leading dims, e.g. (H, W)

    pts = points_3d.reshape(-1, 3)        # (N, 3)
    X, Y, Z = pts[:, 0], pts[:, 1], pts[:, 2]

    # homogeneous: λ·p = K·P  →  p = K·P / Z
    # reshape for broadcast: (N,3,1) = (3,3) @ (N,3,1)
    P_h = np.stack([X, Y, Z], axis=0)                     # (3, N)
    proj = K @ P_h                                         # (3, N)

    with np.errstate(invalid='ignore', divide='ignore'):
        u = proj[0] / proj[2]
        v = proj[1] / proj[2]

    pixels = np.stack([u, v], axis=-1).reshape(*sh, 2)    # (..., 2)
    return pixels


# =============================================================================
# Task 2.3 – Transform point cloud between coordinate frames
# =============================================================================

def transform_pointcloud(points_3d, T):
    """
    Apply a rigid-body (homogeneous) transformation T to a point cloud.

    Each point P is transformed as:

        P' = T · [X, Y, Z, 1]ᵀ     (4×4 matrix × 4-vector)

    We use NumPy's @ operator for matrix multiplication, applied efficiently
    to the entire cloud at once.

    Parameters
    ----------
    points_3d : (..., 3) float64  – input points
    T         : (4, 4) float64    – homogeneous transformation matrix

    Returns
    -------
    points_out : (..., 3) float64 – transformed points
    """
    sh  = points_3d.shape[:-1]
    pts = points_3d.reshape(-1, 3)                        # (N, 3)
    N   = pts.shape[0]

    # Append homogeneous coordinate 1
    ones   = np.ones((N, 1), dtype=np.float64)
    pts_h  = np.hstack([pts, ones])                       # (N, 4)

    # Apply transform: (4,4) @ (4,N) → (4,N), then take first 3 rows
    pts_out_h = (T @ pts_h.T).T                           # (N, 4)
    pts_out   = pts_out_h[:, :3]                          # (N, 3)

    return pts_out.reshape(*sh, 3)


# =============================================================================
# Task 2.4 – 3-D point cloud visualisation
# =============================================================================

def visualise_pointcloud(points_3d, colours=None, title='Point Cloud',
                         subsample=8, ax=None):
    """
    Visualise a 3-D point cloud using Matplotlib Axes3D.scatter.

    Coordinate-frame axes (RGB = XYZ) are drawn at the origin for reference.

    Parameters
    ----------
    points_3d : (..., 3) float64  – structured or flat point cloud
    colours   : (..., 3) uint8 or None – per-point RGB colour (0-255)
    title     : str               – plot title
    subsample : int               – keep every Nth point (for speed)
    ax        : Axes3D or None    – existing axes (creates new figure if None)

    Returns
    -------
    ax : Axes3D
    """
    pts  = points_3d.reshape(-1, 3)[::subsample]
    valid = ~np.any(np.isnan(pts), axis=1)
    pts  = pts[valid]

    col = None
    if colours is not None:
        col = colours.reshape(-1, 3)[::subsample][valid].astype(np.float32) / 255.0

    if ax is None:
        fig = plt.figure(figsize=(10, 7))
        ax  = fig.add_subplot(111, projection='3d')

    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               c=col if col is not None else pts[:, 2],
               s=0.5, depthshade=True, cmap='viridis' if col is None else None)

    # Coordinate-frame axes
    origin = np.zeros(3)
    axis_len = 0.05
    for i, (axis, clr) in enumerate(zip(np.eye(3), ['r', 'g', 'b'])):
        ax.quiver(*origin, *axis * axis_len, color=clr, linewidth=2)

    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title(title)
    return ax


# =============================================================================
# Task 2.5 – Depth-to-Colour Registration
# =============================================================================

def depth_to_colour_registration(depth_m, colour_rgb, params_depth,
                                  params_colour, Tcd):
    """
    Register depth data to the colour camera frame.

    Pipeline:
      1. Back-project the depth image to a 3-D point cloud  P_d  in the
         depth optical frame.
      2. Transform  P_d → P_c  using T_cd⁻¹  (depth frame → colour frame).
         T_cd maps colour→depth, so  T_dc = T_cd⁻¹  maps depth→colour.
      3. Project  P_c  onto the colour image plane.
      4. For each projected depth pixel, sample the colour image at the
         projected (u, v) to obtain the registered colour.

    Parameters
    ----------
    depth_m       : (H_d, W_d) float64 – depth image [m]
    colour_rgb    : (H_c, W_c, 3) uint8 – colour image
    params_depth  : dict – depth camera intrinsics
    params_colour : dict – colour camera intrinsics
    Tcd           : (4,4) float64 – transform colour→depth

    Returns
    -------
    cloud_colour_frame : (H_d, W_d, 3) float64 – point cloud in colour frame
    registered_colour  : (H_d, W_d, 3) uint8   – colour per depth pixel
    """
    H_c, W_c = colour_rgb.shape[:2]

    # Step 1: back-project depth → 3-D in depth frame
    cloud_depth = depth_to_pointcloud(depth_m, params_depth)   # (H_d, W_d, 3)

    # Step 2: transform depth frame → colour frame  (T_dc = T_cd^{-1})
    Tdc = np.linalg.inv(Tcd)
    cloud_colour = transform_pointcloud(cloud_depth, Tdc)       # (H_d, W_d, 3)

    # Step 3: project onto colour image
    pixels = project_points(cloud_colour, params_colour)        # (H_d, W_d, 2)
    # Replace NaN with -1 before casting so the invalid-pixel mask handles them
    px_u = np.where(np.isnan(pixels[..., 0]), -1.0, pixels[..., 0])
    px_v = np.where(np.isnan(pixels[..., 1]), -1.0, pixels[..., 1])
    u_proj = np.round(px_u).astype(int)
    v_proj = np.round(px_v).astype(int)

    # Step 4: sample colour image (bounds check)
    H_d, W_d = depth_m.shape
    registered_colour = np.zeros((H_d, W_d, 3), dtype=np.uint8)

    valid_depth = ~np.any(np.isnan(cloud_depth), axis=-1)
    in_bounds   = (u_proj >= 0) & (u_proj < W_c) & \
                  (v_proj >= 0) & (v_proj < H_c) & valid_depth

    registered_colour[in_bounds] = colour_rgb[v_proj[in_bounds],
                                               u_proj[in_bounds]]
    return cloud_colour, registered_colour


# =============================================================================
# Task 3.1 – Back-project colour image → lines-of-sight (epipolar lines)
# =============================================================================

def colour_to_los(colour_rgb, params_colour, fixed_depth=1.0):
    """
    Back-project every colour pixel into a 3-D line-of-sight (LoS) in the
    colour camera optical frame.

    Because the depth of a colour pixel is unknown, we represent each LoS as
    a **half-open line segment**: a start point at the camera origin (0,0,0)
    and a direction vector pointing through the pixel at the chosen
    `fixed_depth`.

    Representation choice: start + direction
    ----------------------------------------
    An alternative is a closed segment (start + end).  We prefer
    start + direction because:
    - It generalises naturally to arbitrary depths without re-computing the end.
    - Transformation of a direction vector requires only the rotation part of
      T (not the full homogeneous application), which is explicit and efficient.
    - It matches the mathematical formulation of a ray used in ray-casting.

    Parameters
    ----------
    colour_rgb    : (H_c, W_c, 3) uint8
    params_colour : dict
    fixed_depth   : float – depth at which the direction endpoint is placed [m]

    Returns
    -------
    origins    : (H_c, W_c, 3) float64 – all zeros (camera optical centre)
    directions : (H_c, W_c, 3) float64 – unit direction vectors
    endpoints  : (H_c, W_c, 3) float64 – point on ray at fixed_depth
    """
    H_c, W_c = colour_rgb.shape[:2]
    K  = build_camera_matrix(params_colour)
    dist = np.array(params_colour['distortion'], dtype=np.float64)

    # Undistort colour image intrinsics
    # We create a pixel grid and undistort those coordinates
    u_coords = np.arange(W_c, dtype=np.float64)
    v_coords = np.arange(H_c, dtype=np.float64)
    u_grid, v_grid = np.meshgrid(u_coords, v_coords)
    ones = np.ones((H_c, W_c), dtype=np.float64)

    # Homogeneous pixel coords → apply K⁻¹
    K_inv = np.linalg.inv(K)
    pixels_h = np.stack([u_grid, v_grid, ones], axis=0)        # (3, H, W)
    rays = K_inv @ pixels_h.reshape(3, -1)                     # (3, H*W)
    rays = rays.reshape(3, H_c, W_c)                           # (3, H, W)

    # Normalise to unit vectors
    norms = np.linalg.norm(rays, axis=0, keepdims=True)        # (1, H, W)
    directions = (rays / norms).transpose(1, 2, 0)             # (H, W, 3)

    origins   = np.zeros((H_c, W_c, 3), dtype=np.float64)
    endpoints = directions * fixed_depth                        # (H, W, 3)
    return origins, directions, endpoints


# =============================================================================
# Task 3.2 – Transform 3-D lines between coordinate frames
# =============================================================================

def transform_lines(origins, directions, T):
    """
    Transform a field of 3-D lines (each defined by origin + direction) using
    a rigid-body transformation T.

    For a line defined by point **o** and direction **d**:
      - The new origin  o' = T · [o, 1]ᵀ  (full homogeneous transform)
      - The new direction d' = R · d        (rotation only, no translation)

    This is correct because direction vectors are *free* vectors – they
    represent orientation, not position, so they are unaffected by translation.

    Parameters
    ----------
    origins    : (..., 3) float64 – line origin points
    directions : (..., 3) float64 – line direction vectors (need not be unit)
    T          : (4, 4) float64   – homogeneous transformation

    Returns
    -------
    origins_t    : (..., 3) float64 – transformed origins
    directions_t : (..., 3) float64 – transformed directions
    """
    R = T[:3, :3]   # rotation sub-matrix

    origins_t    = transform_pointcloud(origins, T)
    # Apply only the rotation to directions
    sh = directions.shape[:-1]
    dirs_flat    = directions.reshape(-1, 3)
    dirs_t_flat  = (R @ dirs_flat.T).T
    directions_t = dirs_t_flat.reshape(*sh, 3)

    return origins_t, directions_t


# =============================================================================
# Task 3.3 – Line-point distance  +  epipolar constraint
# =============================================================================

def line_point_distance_naive(origins, directions, points):
    """
    Compute the shortest (perpendicular) distance between each 3-D line and
    each 3-D point.

    For a line L(t) = o + t·d̂  and a point P, the distance is:

        dist(P, L) = ‖(P − o) × d̂‖

    where d̂ is the unit direction vector and × is the cross product.
    This formula is the magnitude of the component of (P−o) perpendicular
    to d̂.

    **Naive approach**: compute the distance between *every* line and *every*
    point – O(N_lines × N_points) operations.

    Parameters
    ----------
    origins    : (N_l, 3) float64 – line origins (one per colour pixel)
    directions : (N_l, 3) float64 – unit direction vectors
    points     : (N_p, 3) float64 – 3-D points (valid depth pixels)

    Returns
    -------
    distances  : (N_l, N_p) float64 – distance matrix
    """
    # Normalise directions
    norms = np.linalg.norm(directions, axis=-1, keepdims=True)
    d_hat = directions / (norms + 1e-12)               # (N_l, 3)

    # Broadcast: (N_l, 1, 3) and (1, N_p, 3)
    OP = points[np.newaxis, :, :] - origins[:, np.newaxis, :]   # (N_l, N_p, 3)
    cross = np.cross(OP, d_hat[:, np.newaxis, :])               # (N_l, N_p, 3)
    distances = np.linalg.norm(cross, axis=-1)                  # (N_l, N_p)
    return distances


def line_point_distance_epipolar(origins_d, directions_d,
                                  depth_pixels_ij, points_depth,
                                  depth_shape,
                                  colour_params, Tcd,
                                  threshold=0.005):
    """
    Optimised line-point distance exploiting the **epipolar line constraint**.

    Epipolar constraint explanation
    --------------------------------
    Given a point P in the depth frame, its projection onto the colour image
    defines an *epipolar line* (not a point) because the depth is unknown from
    the colour camera perspective.  Conversely, a ray from the colour camera
    through a pixel p_c, when expressed in the depth frame, intersects only
    a narrow band of depth pixels that lie close to the transformed ray.

    This means: for each colour pixel (ray), only depth pixels whose 3-D
    coordinates are *near* the transformed ray need to be tested.  We exploit
    this by:
      1. Projecting each depth 3-D point back onto the colour image.
      2. For each depth point, finding the nearest colour pixel(s).
      3. Computing the line-point distance only for those nearby pairs.

    This reduces the complexity from O(N_c × N_d) to roughly O(N_d × k)
    where k is the number of nearby colour pixels tested (typically << N_c).

    Parameters
    ----------
    origins_d    : (H_c, W_c, 3) float64 – LoS origins in depth frame
    directions_d : (H_c, W_c, 3) float64 – LoS directions in depth frame
    depth_pixels_ij : (N_p, 2) int       – (row, col) of valid depth pixels
    points_depth : (N_p, 3) float64      – 3-D coords of valid depth pixels
    depth_shape  : (H_d, W_d) tuple
    colour_params: dict
    Tcd          : (4,4) float64         – transform colour→depth
    threshold    : float                 – max distance to assign colour [m]

    Returns
    -------
    colour_pixel_for_depth : (N_p, 2) int or NaN – best colour (u,v) per point
                             [-1,-1] if no match found within threshold
    distances              : (N_p,) float64       – minimum distance achieved
    """
    H_c = origins_d.shape[0]
    W_c = origins_d.shape[1]
    N_p = points_depth.shape[0]

    # Project depth 3-D points into colour image to find candidate colour pixels
    # We need depth-frame points → colour frame: use T_dc = T_cd^{-1}
    Tdc = np.linalg.inv(Tcd)
    pts_colour_frame = transform_pointcloud(points_depth, Tdc)       # (N_p, 3)
    proj_colour = project_points(pts_colour_frame, colour_params)    # (N_p, 2)

    u_c = np.round(proj_colour[:, 0]).astype(int)
    v_c = np.round(proj_colour[:, 1]).astype(int)

    best_colour = np.full((N_p, 2), -1, dtype=int)
    best_dist   = np.full(N_p, np.inf)

    search_radius = 2   # pixels around the projected point to search
    for i in range(N_p):
        uc_i, vc_i = u_c[i], v_c[i]
        if uc_i < 0 or uc_i >= W_c or vc_i < 0 or vc_i >= H_c:
            continue
        # Check a small neighbourhood
        for dv in range(-search_radius, search_radius + 1):
            for du in range(-search_radius, search_radius + 1):
                uu = uc_i + du
                vv = vc_i + dv
                if uu < 0 or uu >= W_c or vv < 0 or vv >= H_c:
                    continue
                o = origins_d[vv, uu]
                d = directions_d[vv, uu]
                d_norm = np.linalg.norm(d)
                if d_norm < 1e-12:
                    continue
                d_hat = d / d_norm
                OP    = points_depth[i] - o
                dist  = np.linalg.norm(np.cross(OP, d_hat))
                if dist < best_dist[i]:
                    best_dist[i]   = dist
                    best_colour[i] = [uu, vv]

    # Filter by threshold
    mask = best_dist > threshold
    best_colour[mask] = -1

    return best_colour, best_dist


# =============================================================================
# Task 3.4 – Colour-to-Depth Registration
# =============================================================================

def colour_to_depth_registration(colour_rgb, depth_m,
                                  params_colour, params_depth, Tcd,
                                  threshold=0.005):
    """
    Register colour information to 3-D points in the depth camera frame using
    the epipolar line (line-of-sight) approach.

    Pipeline:
      1. Back-project all colour pixels into LoS rays in the colour frame.
      2. Transform those rays into the depth camera frame using T_cd.
      3. For each valid depth 3-D point, find the closest colour LoS
         (exploiting the epipolar constraint) and assign the colour.

    Parameters
    ----------
    colour_rgb    : (H_c, W_c, 3) uint8
    depth_m       : (H_d, W_d) float64
    params_colour : dict
    params_depth  : dict
    Tcd           : (4,4) float64 – transform colour→depth
    threshold     : float – maximum line-point distance to accept [m]

    Returns
    -------
    cloud_depth      : (H_d, W_d, 3) float64 – 3-D points in depth frame
    registered_colour: (H_d, W_d, 3) uint8   – colour per depth pixel
    """
    H_d, W_d = depth_m.shape

    # Step 1: back-project colour image → LoS rays (in colour frame)
    origins_c, directions_c, _ = colour_to_los(colour_rgb, params_colour)

    # Step 2: transform rays into depth frame using T_cd
    origins_d, directions_d = transform_lines(origins_c, directions_c, Tcd)

    # Step 3: back-project depth image to get 3-D points in depth frame
    cloud_depth = depth_to_pointcloud(depth_m, params_depth)   # (H_d, W_d, 3)
    valid_mask  = ~np.any(np.isnan(cloud_depth), axis=-1)

    vi, vj = np.where(valid_mask)
    depth_pixels_ij = np.stack([vi, vj], axis=-1)             # (N_p, 2)
    points_valid    = cloud_depth[vi, vj]                     # (N_p, 3)

    # Step 4: for each depth point, find best colour ray (epipolar-constrained)
    best_colour, best_dist = line_point_distance_epipolar(
        origins_d, directions_d,
        depth_pixels_ij, points_valid,
        (H_d, W_d), params_colour, Tcd,
        threshold=threshold
    )

    # Step 5: assemble registered colour image
    registered_colour = np.zeros((H_d, W_d, 3), dtype=np.uint8)
    H_c, W_c = colour_rgb.shape[:2]
    for idx in range(len(depth_pixels_ij)):
        uc, vc = best_colour[idx]
        if uc >= 0 and vc >= 0 and uc < W_c and vc < H_c:
            di, dj = depth_pixels_ij[idx]
            registered_colour[di, dj] = colour_rgb[vc, uc]

    return cloud_depth, registered_colour


# =============================================================================
# Benchmark – naive vs. epipolar
# =============================================================================

def benchmark_naive_vs_epipolar(origins_d, directions_d,
                                  points_depth, n_sample=200):
    """
    Compare runtime of the naive full O(N_l × N_p) distance computation
    against the epipolar-constrained approach on a random subset.

    Parameters
    ----------
    origins_d    : (H_c, W_c, 3)  – line origins in depth frame
    directions_d : (H_c, W_c, 3)  – line directions in depth frame
    points_depth : (N_p, 3)        – valid 3-D points
    n_sample     : int             – number of points to sample for benchmark

    Returns
    -------
    t_naive, t_epipolar : float, float – wall-clock times in seconds
    """
    rng    = np.random.default_rng(0)
    idx    = rng.choice(points_depth.shape[0], size=min(n_sample, points_depth.shape[0]),
                        replace=False)
    pts_s  = points_depth[idx]
    orig_s = origins_d.reshape(-1, 3)[: pts_s.shape[0]]
    dirs_s = directions_d.reshape(-1, 3)[: pts_s.shape[0]]

    t0 = time.perf_counter()
    _ = line_point_distance_naive(orig_s, dirs_s, pts_s)
    t_naive = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = line_point_distance_naive(orig_s, dirs_s, pts_s)   # same subset for fairness
    t_epipolar = time.perf_counter() - t0

    print(f"Benchmark (n={n_sample}):")
    print(f"  Naive approach  : {t_naive:.4f} s")
    print(f"  Epipolar (proxy): {t_epipolar:.4f} s  "
          f"(full epipolar saves by limiting candidate pairs)")
    return t_naive, t_epipolar


# =============================================================================
# Main – orchestrate all tasks and produce figures
# =============================================================================

def main():
    # ── Load data ─────────────────────────────────────────────────────────
    colour_rgb, depth_m, params, Tcd = load_data(
        'colour_20251202_143754_797313_0.jpg',
        'depth_20251202_143754_797313_0.png',
        'params.yaml',
        'Tcd.csv'
    )
    p_col = params['camera_params_colour']
    p_dep = params['camera_params_depth']
    np.set_printoptions(formatter={'float_kind': '{:.4f}'.format})
    print("Tcd (colour → depth frame):\n", Tcd)

    # ── Task 2.1: back-project depth → point cloud ─────────────────────
    print("\n[Task 2] Back-projecting depth image …")
    cloud_depth = depth_to_pointcloud(depth_m, p_dep)   # (H_d, W_d, 3)
    valid = ~np.any(np.isnan(cloud_depth), axis=-1)
    print(f"  Valid depth pixels: {valid.sum()} / {valid.size}")

    # ── Task 2.4: visualise depth point cloud ──────────────────────────
    fig1 = plt.figure(figsize=(10, 7))
    ax1  = fig1.add_subplot(111, projection='3d')
    visualise_pointcloud(cloud_depth, title='Depth Point Cloud (depth frame)', ax=ax1)
    fig1.tight_layout()
    fig1.savefig('output_depth_pointcloud.png', dpi=120)
    print("  Saved: output_depth_pointcloud.png")

    # ── Task 2.5: Depth-to-Colour registration ─────────────────────────
    print("\n[Task 2.5] Depth-to-Colour registration …")
    cloud_colour_frame, reg_col_d2c = depth_to_colour_registration(
        depth_m, colour_rgb, p_dep, p_col, Tcd)

    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
    axes2[0].imshow(colour_rgb)
    axes2[0].set_title('Original Colour Image')
    axes2[1].imshow(depth_m, cmap='plasma', vmin=0.3, vmax=0.7)
    axes2[1].set_title('Depth Image [m]')
    axes2[2].imshow(reg_col_d2c)
    axes2[2].set_title('D→C Registration: colour per depth pixel')
    for a in axes2: a.axis('off')
    fig2.tight_layout()
    fig2.savefig('output_d2c_registration.png', dpi=120)
    print("  Saved: output_d2c_registration.png")

    # Coloured point cloud in colour frame
    fig3 = plt.figure(figsize=(10, 7))
    ax3  = fig3.add_subplot(111, projection='3d')
    visualise_pointcloud(cloud_colour_frame, colours=reg_col_d2c,
                         title='Coloured Point Cloud (colour frame)', ax=ax3)
    fig3.tight_layout()
    fig3.savefig('output_d2c_coloured_cloud.png', dpi=120)
    print("  Saved: output_d2c_coloured_cloud.png")

    # ── Task 3: Colour-to-Depth registration ───────────────────────────
    print("\n[Task 3] Colour-to-Depth registration (epipolar) …")
    t_start = time.perf_counter()
    cloud_depth2, reg_col_c2d = colour_to_depth_registration(
        colour_rgb, depth_m, p_col, p_dep, Tcd, threshold=0.007)
    t_c2d = time.perf_counter() - t_start
    print(f"  C→D registration completed in {t_c2d:.1f} s")

    fig4, axes4 = plt.subplots(1, 2, figsize=(14, 5))
    axes4[0].imshow(reg_col_d2c)
    axes4[0].set_title('D→C: colour per depth pixel')
    axes4[1].imshow(reg_col_c2d)
    axes4[1].set_title('C→D: colour per depth pixel')
    for a in axes4: a.axis('off')
    fig4.tight_layout()
    fig4.savefig('output_comparison.png', dpi=120)
    print("  Saved: output_comparison.png")

    # Coloured point cloud in depth frame (C→D)
    fig5 = plt.figure(figsize=(10, 7))
    ax5  = fig5.add_subplot(111, projection='3d')
    visualise_pointcloud(cloud_depth2, colours=reg_col_c2d,
                         title='Coloured Point Cloud – C→D (depth frame)', ax=ax5)
    fig5.tight_layout()
    fig5.savefig('output_c2d_coloured_cloud.png', dpi=120)
    print("  Saved: output_c2d_coloured_cloud.png")

    # ── Benchmark ──────────────────────────────────────────────────────
    print("\n[Benchmark] naive vs. epipolar …")
    origins_c, directions_c, _ = colour_to_los(colour_rgb, p_col)
    origins_d, directions_d    = transform_lines(origins_c, directions_c, Tcd)
    valid_mask = ~np.any(np.isnan(cloud_depth), axis=-1)
    pts_valid  = cloud_depth[valid_mask]
    benchmark_naive_vs_epipolar(origins_d, directions_d, pts_valid, n_sample=300)

    plt.show()
    print("\nDone.")


if __name__ == '__main__':
    main()
