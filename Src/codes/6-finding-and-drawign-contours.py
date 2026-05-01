import cv2
import numpy as np
import matplotlib.pyplot as plt

# choice = input("Enter a number (from 1-10): ")

try:
    print("Select an image to find the gsm")
    choice = int(input("Enter a number (from 1-10): "))
    if 1 <= choice <= 10:
        print(f"You entered: {choice}")
        choice = str(choice)

        image_path = f"Src/data/test-data/test{choice}.jpg"

        image = cv2.imread(image_path)
        bgr_image = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)

        #copy of original
        copy_image = np.copy(bgr_image)


        if image is not None:

            # Get the dimensions of the image
            height, width, channels = image.shape
            print(f"Image Dimensions - Height: {height}, Width: {width}, Channels: {channels}")

            # Minimum dimension
            min_dimension = min(height, width)
            print(f"Minimum Dimension: {min_dimension}")

            # Crop the image to a square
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
                f"\n\nStandard Deviation -\n Top-left: {std_dev_top_left},\n Top-right: {std_dev_top_right},\n "
                f"Bottom-left: {std_dev_bottom_left},\n Bottom-right: {std_dev_bottom_right}\n\n"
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


            # Find contours in the binary image to identify the shapes of the yarn.
            contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Draw contours on a copy of the original image
            contour_image = cv2.cvtColor(evenly_distributed_image, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(contour_image, contours, -1, (255, 0, 0), 1)

            # Initialize variables for yarn count and total contour area
            yarn_count = len(contours)
            total_contour_area = 0
            
            # Calculate contour area
            for contour in contours:
                contour_area = cv2.contourArea(contour)
                total_contour_area += contour_area

            # Calculate yarn density (contour area normalized by image area)
            image_area = evenly_distributed_image.shape[0] * evenly_distributed_image.shape[1]
            yarn_density = total_contour_area / image_area

            # Print the results
            print(f"Yarn Count: {yarn_count}")
            print(f"Total Contour Area: {total_contour_area}")
            print(f"Yarn Density: {yarn_density}")
            copy_image
            # Assumptions
            median_fabric_thickness = 0.001  # Assumed fabric thickness in meters
            yarn_linear_density = 400  # Yarn linear density in grams per meter
            weave_strength = 2000

            # Calculate GSM
            estimated_gsm = yarn_density * median_fabric_thickness * yarn_linear_density * weave_strength
            estimated_gsm = round(estimated_gsm, 2)

            position = (100,220)
            text = "Estimated GSM: "+str(estimated_gsm)+" gsm"

            # Font settings
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 3  # Increased font size
            font_color = (255, 0, 0)  # Blue color in BGR
            thickness = 5
            # cv2.putText(bgr_image,text,position,font,1.5,(255,0,0),5)

            # Calculate the size of the text box
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            top_left = (position[0], position[1] - text_height - baseline)
            bottom_right = (position[0] + text_width, position[1] + baseline)

            # Draw the background rectangle
            cv2.rectangle(bgr_image, top_left, bottom_right, (0, 0, 0), cv2.FILLED)  # Black background

            # Put the text on the image
            cv2.putText(bgr_image, text, position, font, font_scale, font_color, thickness)


            # Print the result
            print(f"Estimated GSM: {estimated_gsm} gsm")


            # Display images using Matplotlib
            plt.figure(figsize=(16, 4))

            plt.subplot(1, 1, 1)
            plt.imshow(bgr_image, 'Greys_r')
            plt.title('Output Image')
            plt.axis('off')

            # plt.subplot(2, 3, 2)
            # plt.imshow(top_right_quarter, 'Greys_r')
            # plt.title('Top Right Quarter')
            # plt.axis('off')

            # plt.subplot(2, 3, 4)
            # plt.imshow(bottom_left_quarter, 'Greys_r')
            # plt.title('Bottom Left Quarter')
            # plt.axis('off')
            
            # plt.subplot(2, 3, 5)
            # plt.imshow(bottom_right_quarter, 'Greys_r')
            # plt.title('Bottom Right Quarter')
            # plt.axis('off')

            plt.show()

        else:
            print(f"Error: Unable to load the image from {image_path}")
    else:
        print("Error: The number must be between 1 and 10.")
except ValueError:
    print("Error: Invalid input. Please enter a number between 1 and 10.")


# image_dict = {"1":"test1","2":"test2","3":"test3","4":"mtest4","5":"mtest5","6":"mtest6"}


