import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = "Src/data/test-data/test2.jpg"

image = cv2.imread(image_path)

if image is not None:
    height, width, channels = image.shape

    print(f"Image Dimensions - Height: {height}, Width: {width}, Channels: {channels}")

    min_dimension = min(height, width)

    print(f"Minimum Dimension: {min_dimension}")

    image = image[:min_dimension, :min_dimension, :]

    cropped_height, cropped_width, _ = image.shape

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Equalize the histogram
    equalized_gray_image = cv2.equalizeHist(gray_image)

    # Divide the equalized image into 4 equal parts
    height_half = cropped_height // 2
    width_half = cropped_width // 2

    print(f"Half Image Dimensions - Height: {height_half}, Width: {width_half}")

    # Top-left quarter
    top_left_quarter = equalized_gray_image[:height_half, :width_half]

    # Top-right quarter
    top_right_quarter = equalized_gray_image[:height_half, width_half:]

    # Bottom-left quarter
    bottom_left_quarter = equalized_gray_image[height_half:, :width_half]

    # Bottom-right quarter
    bottom_right_quarter = equalized_gray_image[height_half:, width_half:]

    # Calculate standard deviation for each quarter
    std_dev_top_left = np.std(top_left_quarter)
    std_dev_top_right = np.std(top_right_quarter)
    std_dev_bottom_left = np.std(bottom_left_quarter)
    std_dev_bottom_right = np.std(bottom_right_quarter)

    print(
        f"Standard Deviation - Top-left: {std_dev_top_left}, Top-right: {std_dev_top_right}, "
        f"Bottom-left: {std_dev_bottom_left}, Bottom-right: {std_dev_bottom_right}"
    )

    quarters_std_dev = [
        std_dev_top_left,
        std_dev_top_right,
        std_dev_bottom_left,
        std_dev_bottom_right,
    ]
    max_std_dev_index = np.argmax(quarters_std_dev)

    # Display the image with the highest contrast
    evenly_distributed_image = [
        top_left_quarter,
        top_right_quarter,
        bottom_left_quarter,
        bottom_right_quarter,
    ][max_std_dev_index]

    threshold_value = 175
    _, binary_image = cv2.threshold(evenly_distributed_image, threshold_value, 255, cv2.THRESH_BINARY)


    # Display images using Matplotlib
    plt.figure(figsize=(16, 4))

    plt.subplot(1, 1, 1)
    plt.imshow(binary_image, cmap='gray')
    plt.title('Thershold image')
    plt.axis('off')
    

    plt.show()

else:
    print(f"Error: Unable to load the image from {image_path}")
