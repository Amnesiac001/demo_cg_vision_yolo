import cv2
import numpy as np

# 创建红色图片（OpenCV是BGR格式：B G R → 红色是(0,0,255)）
img = np.zeros((300, 300, 3), dtype=np.uint8)
img[:] = (0, 0, 255)

# WSL无法弹出窗口，注释显示代码
# cv2.imshow("test", img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# 保存图片
cv2.imwrite("test_red.jpg", img)
print("图片保存成功！")
