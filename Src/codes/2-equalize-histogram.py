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
else:
    print(f"Error: Unable to load the image from {image_path}")
    
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Equalize the histogram
equalized_gray_image = cv2.equalizeHist(gray_image)

# Display the images
plt.figure(figsize=(8, 4))

# Grayscale Image
plt.subplot(2, 2, 1)
plt.imshow(gray_image, cmap='gray')
plt.title('Grayscale Image')
plt.axis('off')

# Calculate and plot the histogram of the grayscale image
plt.subplot(2, 2, 2)
plt.hist(gray_image.flatten(), bins=256, range=[0,256], color='gray', alpha=0.7)
plt.title('Grayscale Image Histogram')
plt.xlabel('Pixel Value')
plt.ylabel('Frequency')

# Equalized Grayscale Image
plt.subplot(2, 2, 3)
plt.imshow(equalized_gray_image, cmap='gray')
plt.title('Equalized Grayscale Image')
plt.axis('off')

# Calculate and plot the histogram of the equalized grayscale image
plt.subplot(2, 2, 4)
plt.hist(equalized_gray_image.flatten(), bins=256, range=[0,256], color='gray', alpha=0.7)
plt.title('Equalized Grayscale Image Histogram')
plt.xlabel('Pixel Value')
plt.ylabel('Frequency')

plt.show()