import cv2
import numpy as np
import torch

from model.fuse import LazyUFusion
from model.reg import LazyMatchFormer
from model.sam import LazySAM
from utils.plot import make_matching_plot
from utils.utils import filter_points, letterbox_image, TPS


def sa_dnet(ir_image, vi_image, text, reg=LazyMatchFormer(), fuse=LazyUFusion(), sam=LazySAM(), size=None, is_sa=True,
            is_mask=False, is_fig_match=True):
    if size is None:
        size = (vi_image.shape[1], vi_image.shape[0])
    resize_ir_image = letterbox_image(ir_image, size)
    resize_vi_image = letterbox_image(vi_image, size)
                
    # resize_ir_Y, resize_ir_Cr, resize_ir_Cb = cv2.split(cv2.cvtColor(resize_ir_image, cv2.COLOR_BGR2YCrCb))
    # resize_vi_Y, resize_vi_Cr, resize_vi_Cb = cv2.split(cv2.cvtColor(resize_vi_image, cv2.COLOR_BGR2YCrCb))
    # 提取亮度通道用于匹配计算（仅计算用，不影响可视化）
    # 注意：此处仍需转换为Y通道供reg模块，但可视化用原始BGR
    resize_ir_Y = cv2.cvtColor(resize_ir_image, cv2.COLOR_BGR2GRAY)  # 直接转灰度（等效于Y通道）
    resize_vi_Y = cv2.cvtColor(resize_vi_image, cv2.COLOR_BGR2GRAY)
    with torch.no_grad():
        ir_mkpst, vi_mkpst = reg(resize_ir_Y, resize_vi_Y)

        all_ir_pts = []  # 存储所有类别的IR关键点
        all_vi_pts = []  # 存储所有类别的VI关键点
        all_colors = []  # 存储每个关键点的颜色
        
        # if is_sa:
        #     ir_mask = sam.predict(resize_ir_image, text)
        #     vi_mask = sam.predict(resize_vi_image, text)
        #     ir_mkpst, vi_mkpst = filter_points(ir_mask.sum(dim=0).numpy(), vi_mask.sum(dim=0).numpy(), ir_mkpst,
        #                                        vi_mkpst)
        # 2. 语义感知：获取所有类别的mask（可能多个实例）
        all_ir_masks = None
        all_vi_masks = None
        if is_sa:
            # SAM返回的masks形状：[N, H, W]，N为检测到的实例数
            ir_masks = sam.predict(resize_ir_image, text)  # 多实例mask
            vi_masks = sam.predict(resize_vi_image, text)
            
            all_ir_masks = ir_masks  # 保存所有IR图像的mask
            all_vi_masks = vi_masks  # 保存所有VI图像的mask
            
            # 过滤关键点：保留每个mask内的关键点（合并所有mask的关键点）
            filtered_ir = []
            filtered_vi = []
            # 遍历所有实例的mask（避免索引越界）
            for i in range(min(len(ir_masks), len(vi_masks))):
                ir_mask = ir_masks[i].numpy()  # 第i个实例的IR mask
                vi_mask = vi_masks[i].numpy()  # 第i个实例的VI mask
                # 过滤该实例mask内的关键点
                ir_kp, vi_kp = filter_points(ir_mask, vi_mask, ir_mkpst, vi_mkpst)
                filtered_ir.append(ir_kp)
                filtered_vi.append(vi_kp)
            
            # 合并所有实例的关键点（若需单独保留类别，可在此记录类别信息）
            if filtered_ir and filtered_vi:
                ir_mkpst = np.vstack(filtered_ir)
                vi_mkpst = np.vstack(filtered_vi)
            else:
                # 若无检测到目标，保留原始关键点
                pass
                
            # if is_mask:
            #     resize_ir_Y = resize_ir_Y * (np.where(ir_mask.sum(dim=0) > 0, 1, 0).astype(np.uint8))
            if is_mask and all_ir_masks is not None:
                # 合并所有IR mask（取并集）
                ir_mask_combined = np.any(all_ir_masks.numpy(), axis=0).astype(np.uint8)
                resize_ir_Y = resize_ir_Y * ir_mask_combined
        
    
    match_image = None
    if is_fig_match:
        # 为每个实例分配不同颜色（循环使用预设颜色）
        colors = ["#86FC14", "#FF5733", "#33FF57", "#3357FF", "#F3FF33", "#FF33F3", "#33FFF3"]
        num_masks = min(len(all_ir_masks) if all_ir_masks is not None else 1, len(colors))
        match_colors = []
        # 为每个实例的关键点分配颜色
        if filtered_ir:
            for i in range(len(filtered_ir)):
                color = colors[i % len(colors)]
                match_colors.extend([color] * len(filtered_ir[i]))
        else:
            match_colors = ["#86FC14"] * len(ir_mkpst)
        # 生成匹配图
        # 关键修改：将 BGR 转换为 RGB，解决红蓝通道反转
        ir_rgb = cv2.cvtColor(resize_ir_image, cv2.COLOR_BGR2RGB)
        vi_rgb = cv2.cvtColor(resize_vi_image, cv2.COLOR_BGR2RGB)
        match_image = make_matching_plot(
            ir_rgb, vi_rgb, 
            ir_mkpst, vi_mkpst, 
            ir_mkpst, vi_mkpst,
            match_colors,  # 多颜色区分
            "", 
            path="assets/tmp.jpg"
        )
    # if is_fig_match:
    #     # 关键修改：将 BGR 转换为 RGB，解决红蓝通道反转
    #     ir_rgb = cv2.cvtColor(resize_ir_image, cv2.COLOR_BGR2RGB)
    #     vi_rgb = cv2.cvtColor(resize_vi_image, cv2.COLOR_BGR2RGB)
    #     match_image = make_matching_plot(
    #         ir_rgb,  # 传入 RGB 图像
    #         vi_rgb,  # 传入 RGB 图像
    #         ir_mkpst, vi_mkpst, ir_mkpst, vi_mkpst,
    #         ["#86FC14" for i in range(ir_mkpst.shape[0])], "", path="assets/tmp.jpg")
  
    return match_image, ir_mkpst, vi_mkpst