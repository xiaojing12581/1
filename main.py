import cv2

from utils.predict import sa_dnet


if __name__ == "__main__":
    text_prompt = 'airplane, storage tank, baseball diamond, tennis court, basketball court, ground track field, vehicle, bridge, harbor, ship, person, building, tree'
    ir_image = cv2.imread("assets/ir/1.png")
    vi_image = cv2.imread("assets/vi/2.png")
    # match_image, fuse_image = sa_dnet(ir_image, vi_image, "person", is_mask=False)
    # cv2.imwrite("assets/person_matching.jpg", match_image)
    # cv2.imwrite("assets/person_unmask_fuse_image.jpg", fuse_image)
    # match_image, ir_mkpst, vi_mkpst = sa_dnet(ir_image, vi_image, "car", 
    #                                           is_sa=False,  # 禁用SAM模型（最消耗内存的模块）
    #                                           is_mask=False,
    #                                          is_fig_match=True)
    match_image, ir_mkpst, vi_mkpst = sa_dnet(ir_image, vi_image, text=text_prompt, is_mask=False)
    # 保存匹配可视化图像
    if match_image is not None:
        cv2.imwrite("assets/result/1test.jpg", match_image)
    
    # # 可选：保存关键点坐标（以文本文件形式）
    # import numpy as np
    # np.savetxt("assets/ir_keypoints.txt", ir_mkpst, fmt="%.2f")  # 红外图像关键点
    # np.savetxt("assets/vi_keypoints.txt", vi_mkpst, fmt="%.2f")  # 可见光图像关键点