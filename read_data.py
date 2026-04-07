#!/usr/bin/env python3
import cv2
import yaml
import numpy as np
import matplotlib.pyplot as plt


def main():
    colour_image_bgr = cv2.imread('colour_20251202_143754_797313_0.jpg')
    depth_image_mm = cv2.imread('depth_20251202_143754_797313_0.png', cv2.IMREAD_ANYDEPTH)
    with open('params.yaml', 'r', encoding="utf8") as yaml_file:
        params = yaml.safe_load(yaml_file)

    depth_scale = params["camera_params_depth"]["png_depth_scale"]

    print("colour image dimensions: ", colour_image_bgr.shape, colour_image_bgr.dtype)
    print("depth image dimensions: ", depth_image_mm.shape, depth_image_mm.dtype)
    print(f"depth scale: {depth_scale} [units per metre]")

    # NOTE:
    # The colour image stores colour values as 8bit integer [0, 255]. OpenCV uses the colour
    # channel order BGR, the inverse of the otherwise commonly used order RGB.
    # The depth image stores distance values as 16 bit integer [0, 2**16]. The distance is
    # represented in millimetre. Depth values of 0 mark invalid data.

    assert colour_image_bgr.dtype == np.uint8
    assert depth_image_mm.dtype == np.uint16
    assert depth_scale == 1000

    # Convert colour from BGR to RGB and depth from millimetre (int) to metre (float). Mark invalid
    # depth readings with NaN. Do not use these invalid depth pixel for computation.
    depth_image = depth_image_mm/1000
    depth_image[depth_image_mm==0] = np.nan
    colour_image = cv2.cvtColor(colour_image_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.canvas.manager.set_window_title("RGB-D")
    axes[0].matshow(colour_image)
    axes[0].set_title("colour")
    axes[1].matshow(depth_image, vmin=0.35, vmax=0.55)
    axes[1].set_title("depth [m]")
    plt.tight_layout()

    cfx = params["camera_params_colour"]["fx"]
    cfy = params["camera_params_colour"]["fy"]
    ccx = params["camera_params_colour"]["cx"]
    ccy = params["camera_params_colour"]["cy"]
    ccoeffs = params["camera_params_colour"]["distortion"]

    dfx = params["camera_params_depth"]["fx"]
    dfy = params["camera_params_depth"]["fy"]
    dcx = params["camera_params_depth"]["cx"]
    dcy = params["camera_params_depth"]["cy"]
    dcoeffs = params["camera_params_depth"]["distortion"]

    print("Camera parameters:")
    print("Colour:")
    print(f"  focal lengths: {cfx}, {cfy}")
    print(f"  centre: {ccx}, {ccy}")
    print(f"  distortion coefficients (k1, k2, p1, p2, k3, k4, k5, k6): {ccoeffs}")
    print("Depth:")
    print(f"  focal lengths: {dfx}, {dfy}")
    print(f"  centre: {dcx}, {dcy}")
    print(f"  distortion coefficients (k1, k2, p1, p2, k3, k4, k5, k6): {dcoeffs}")

    Tcd = np.genfromtxt('Tcd.csv', delimiter=',', dtype=float)
    np.set_printoptions(formatter={'float_kind': "{:.3f}".format})
    print(f"Transformation from colour to depth optical frame:\n{Tcd}")

    plt.show()

if __name__ == '__main__':
    main()
