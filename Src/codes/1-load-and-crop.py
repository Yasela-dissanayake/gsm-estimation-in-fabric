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
    
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Display the images
plt.figure(figsize=(8, 4))

# Original Image
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

# Grayscale Image
plt.subplot(1, 2, 2)
plt.imshow(gray, cmap='gray')
plt.title('Grayscale Image')
plt.axis('off')

plt.show()