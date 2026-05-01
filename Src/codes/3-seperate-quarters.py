import cv2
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

    plt.figure(figsize=(16, 4))

    # Divided Images
    plt.subplot(2, 2, 1)
    plt.imshow(top_left_quarter, cmap='gray')
    plt.title('Top-left Quarter')
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.imshow(top_right_quarter, cmap='gray')
    plt.title('Top-right Quarter')
    plt.axis('off')
    
    plt.subplot(2, 2, 3)
    plt.imshow(bottom_left_quarter, cmap='gray')
    plt.title('Bottom-left Quarter')
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.imshow(bottom_right_quarter, cmap='gray')
    plt.title('Bottom-right Quarter')
    plt.axis('off')

    plt.show()

else:
    print(f"Error: Unable to load the image from {image_path}")