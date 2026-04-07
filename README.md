# Assignment: Image Registration


## Introduction

You are given a colour and depth image captured by an Orbbec Femto Bolt RGB-D camera. These images are taken by different cameras, located at different positions within the sensor:

![](doc/RGB-D.svg)

These two images have different resolution and aspect ratio and their pixel coordinates do not correspond. In order to make use of the colour and depth information in the same coordinate frame, both images have to be registered to each other. This can be done in two ways:
1. we can project and transform the depth and 3D points from the depth camera coordinate frame to the colour camera coordinate frame, or
2. we can use the epipolar line constrain to assign the colour value of a pixel in the colour image to 3D points in the depth colour frame.

You are also given the camera intrinsics and distortion coefficients for the colour and the depth camera, as well as the 3D transformation from the colour to the depth optical frame.


## Data

This project contains the following files:
- [`colour_20251202_143754_797313_0.jpg`](./colour_20251202_143754_797313_0.jpg): 3-channel colour image
- [`depth_20251202_143754_797313_0.png`](./colour_20251202_143754_797313_0.jpg): depth image, containing depth readings as 16 bit integer values representing the distance in millimetre, a `0` indicates invalid depth readings
- [`params.yaml`](./params.yaml) camera parameters:
    - `Tcd`: row-major serialised homogeneous $4 \times 4$ transformation matrix, transformation from colour camera optical frame to depth camera optical frame (a.k.a. extrinsic matrix)
    - `cx` and `cy`: centre point (a.k.a. principle point)
    - `fx` and `fy`: focal length in pixel units
    - `distortion`: distortion coefficients in the order $[k_1, k_2, p_1, p_2, k_3, k_4, k_5, k_6]$
    - `image_height` and `image_width`: image resolution
    - `png_depth_scale`: number of units corresponding to a depth of 1 metre
- [`Tcd.csv`](./Tcd.csv): for convenience, this is the same as `Tcd`, but already reshaped into the $4 \times 4$ homogeneous transformation matrix

The script [`read_data.py`](./read_data.py) provides an example how to read the data and visualise images.


## Instructions

Implement the following tasks in Python using common numerical and computer vision libraries listed in [References](#references). Provide your implementation in a git repo, including the documentation as markdown file `README.md`. Provide two markdown files, linked from the main `README.md`:
1. `CODE.md`: instructions how to use your script
2. `REPORT.md`: documentation of the methods and equations you use as well as intermediate results

The maximum points that can be awarded per tasks and subtask (100 Points in total) is given in square brackets. There are additional bonus points (+ P).


### 1. Project Report [20 P]

Document your code with comments to explain what functions do, what data they take as input, and what they provide as output. Document how to run your scripts and what their expected input and output is. Your code must be reusable and executable by itself. For example, do not use absolute paths or hardcoded paths pointing outside of your project folder.

From your report, it must be visible that you understand the functionality of your implementation in detail. Show the equations that you use, how they are derived, and how they related to your implementation. Show the core implementations of equations only.


### 2. Depth-to-Colour Registration [40 P]

1. Write a function that takes a depth image and the camera parameters as input and provides the back-projected point cloud as output. [10 P]
    - Apply distortion coefficients using the OpenCV function `cv2.undistort`. [1 P]
    - Implement the back-projection using NumPy only. Do not use OpenCV. [5 P]
    - Use homogeneous matrices and coordinates. Hint: Use `np.arange` and `np.meshgrid` to create a coordinate grid for pixel coordinates and `np.stack` to append the `1` for the homogeneous coordinates. [2 P]
    - Provide either the structured or unstructured point cloud. Explain the difference between a structured and an unstructured point cloud, the advantage and disadvantage of both, and justify your choice. [2 P]
    - Mask out invalid depth readings with `np.nan`. Do not provide a point cloud with point coordinates from invalid depth readings.

2. Write a function that takes a point cloud and camera intrinsics as input and projects the 3D points onto the image. Implement the project using NumPy only. [5 P]

3. Write a function that transforms a point cloud from one coordinate frame to another using a homogeneous transformation matrix. Hint: Use the `@` operator in NumPy for matrix multiplication. [5 P]

4. Write a function that visualises a point cloud, with optional matching colour, in 3D using Matplotlib (`Axes3D.scatter`) or Open3D (`open3d.visualization.draw_geometries`). Include coordinate frame axes and axis labels. [5 P]

5. Use your projection and transformation functions to register the depth data to the colour frame and to create a coloured point cloud. [15 P]
    - Note: You have to rectified the colour and depth image with their respective camera parameters.
    - Visualise and explain the registration process in detail. Justify your decisions.
    - Show intermediate results, such as projected and transformed point clouds, and the final registered colour point cloud. Hint: You can see at object edges, how well your colour and depth data is registered.


### 3. Colour-to-Depth Registration [30 P]

1. Write a function that takes a colour image and the camera parameters and provides the back-projected line-of-sights, or epipolar lines. [7 P]
    - Note that this is very similar to the depth back-projection. This time, the distance of the point is unknown in the colour camera frame. Chose a fixed depth of 1 metre.
    - You can represent the line either as a closed line segment with start and end point, or as half-open line segment with start point and direction vector. Justify your choice of representation, considering later transformation functions.

2. Write a function that transforms 3D lines from one coordinate frame to another using a homogeneous transformation matrix. [3 P]

3. Write a function that computes the line-point distance between a 3D line and 3D points. [10 P]
    - Implement this using NumPy only. [7 P]
    - Explain the epipolar line constraint. How can it be used to make this process more efficient? [3 P]
    - Bonus: Optimise this process by taking advantage of the epipolar line constraint. Benchmark (measure the runtime) of the naive approach and compare this the optimised approach via the epipolar line constraint. [Bonus +10 P]

4. Use the projection and transformation functions to register the colour information from the colour camera to the 3D points in the depth frame. [10 P]
    - Note that these functions are conceptionally similar to the functions for the Depth to Colour Registration, which associated points to colour in the colour camera frame. Here, the relation is reversed and you have to related the colour to the 3D points in the depth camera frame.
    - Visualise and explain the registration process in detail. Justify your decisions.
    - Show intermediate results, such as projected and transformed point clouds and lines, and the final registered colour point cloud.


### 4. Discussion [10 P]

These two registration procedures both provide a registered point cloud, where each 3D coordinate is associated with a colour value.

Compare the results from both registration procedures. What is the difference? What is causing the difference? When would you use which approach?


## References
- [Femto Bolt Hardware Specifications](https://doc.orbbec.com/documentation/Orbbec%20Femto%20Bolt%20Documentation/Femto%20Bolt%20Hardware%20Specifications)
- [NumPy Documentation](https://numpy.org/doc/stable/reference/index.html)
- [OpenCV Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
- [Open3D Visualisation](https://www.open3d.org/docs/latest/tutorial/Basic/visualization.html)
- [Matplotlib 3D Plotting Examples](https://matplotlib.org/stable/gallery/mplot3d/index.html)
- [Point-Line Distance](https://mathworld.wolfram.com/Point-LineDistance3-Dimensional.html)
- Markdown Tutorials:
    - [Basic Markdown Syntax](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax)
    - [Mathematical Expressions in GitHub Markdown Files](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions)
