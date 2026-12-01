import cv2

screenshot_path = r"C:/Users/karth/.gemini/antigravity/brain/2a67e506-cd40-4cc9-8256-60208f4f5bce/.user_uploaded/media_1791959196584_ce0f0e87.png"
sc = cv2.imread(screenshot_path)
print("Screenshot shape:", sc.shape)

# Find where the raw input image is in the screenshot
# In the 1920x1080 screenshot:
# The raw input image is around y=380:680, x=270:430
football_crop = sc[390:670, 275:425]
cv2.imwrite("assets/test_samples/user_football_test.png", football_crop)
print("Saved user_football_test.png, shape:", football_crop.shape)

