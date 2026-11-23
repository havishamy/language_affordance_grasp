import cv2
import numpy as np

def yolo_seg_to_mask(txt_path, img_h, img_w):
    """
    将 YOLO 分割 txt 转成 mask（0/1）
    """
    mask = np.zeros((img_h, img_w), dtype=np.uint8)

    with open(txt_path, "r") as f:
        for line in f.readlines():
            data = line.strip().split()
            cls = int(data[0])
            poly = list(map(float, data[1:]))

            # 解析 polygon 点
            pts = []
            for i in range(0, len(poly), 2):
                x = int(poly[i] * img_w)
                y = int(poly[i+1] * img_h)
                pts.append([x, y])

            pts = np.array([pts], dtype=np.int32)

            # 根据 polygon 填充掩膜
            cv2.fillPoly(mask, pts, 1)

    return mask


def apply_mask(img, mask):
    """
    保留前景，背景置黑
    """
    mask_3c = np.dstack([mask, mask, mask])
    result = img * mask_3c
    return result


# ------------------------------
# 使用示例
# ------------------------------

img_path = "/home/dsj/data1/dataset/my_yolo/instances_train2017/images/ce_000021.jpg"
txt_path = "/home/dsj/data1/dataset/my_yolo/instances_train2017/labels_seg/ce_000021.txt"

img = cv2.imread(img_path)
h, w = img.shape[:2]

# 1. 从 YOLO polygon 格式获取 mask
mask = yolo_seg_to_mask(txt_path, h, w)  # 0/1 掩膜

# 2. 抠图：保持原图 RGB，背景黑色
result = apply_mask(img, mask)

cv2.imwrite("masked.png", result)
