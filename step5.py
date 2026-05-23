import cv2

# 读取上一步生成的二值图
img = cv2.imread("binary.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 查找轮廓
contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 在原图上画出轮廓，红色，线宽2
cv2.drawContours(img, contours, -1, (0, 0, 255), 2)

# 保存结果
cv2.imwrite("contours.jpg", img)
print(f"找到轮廓数量：{len(contours)}，已保存为 contours.jpg")
