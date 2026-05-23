import cv2

# 读取已生成的红色图片
img = cv2.imread("test_red.jpg")

# 转灰度图
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 二值化
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# 保存
cv2.imwrite("gray.jpg", gray)
cv2.imwrite("binary.jpg", binary)
print("灰度图、二值图保存完成！")
