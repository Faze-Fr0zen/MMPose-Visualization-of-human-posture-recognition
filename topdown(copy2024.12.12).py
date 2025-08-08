# Copyright (c) OpenMMLab. All rights reserved.
# coding: utf-8
import logging
import mimetypes
import os
import pyrealsense2 as rs
import time
import cv2
import pyqtgraph as pg
import json_tricks as json
import mmcv
import mmengine
import numpy as np
from argparse import ArgumentParser
from mmengine.logging import print_log
from mmpose.apis import inference_topdown
from mmpose.apis import init_model as init_pose_estimator
from mmpose.evaluation.functional import nms
from mmpose.registry import VISUALIZERS
from mmpose.structures import merge_data_samples, split_instances
from mmpose.utils import adapt_mmdet_pipeline
try:
    from mmdet.apis import inference_detector, init_detector
    has_mmdet = True
except (ImportError, ModuleNotFoundError):
    has_mmdet = False

# @func_time 时间装饰器
def func_time(func):
    def inner(*args, **kw):
        start_time = time.time()
        func(*args, **kw)
        end_time = time.time()
        print('装饰器函数运行时间为：', end_time - start_time, 's')
    return inner

# 创建 QApplication 实例
app = pg.mkQApp()

# 创建窗口和绘图布局
win = pg.GraphicsLayoutWidget()
win.setWindowTitle('Static Plot with PyQtGraph')
win.setGeometry(100, 100, 2000, 1200)

# 添加子图
img_item = pg.ImageItem()
ax_video = win.addPlot(title="Video")
ax_video.addItem(img_item)
ax_video.hideAxis('left')
ax_video.hideAxis('bottom')
# 设置子图的比例
ax_video.setAspectLocked(lock=True, ratio=1.0)  # 锁定纵横比
# ax_video.enableAutoRange()  # 启用自动缩放
# 设置子图的固定尺寸
ax_video.setFixedHeight(480)  # 设置子图的固定高度
ax_video.setFixedWidth(640)   # 设置子图的固定宽度

ax_left_angle = win.addPlot(title="Left Angle")
ax_right_angle = win.addPlot(title="Right Angle")
ax_left_arm_angle = win.addPlot(title="Left Arm Angle")
ax_right_arm_angle = win.addPlot(title="Right Arm Angle")
ax_hand_depth = win.addPlot(title="Hand Depth")

# 设置图表属性
ax_left_angle.setLabel('left', 'Left Angle (degrees)')
ax_left_angle.setLabel('bottom', 'Time (s)')
ax_left_angle.setYRange(0, 180)  # 设置Y轴范围从-1.5到1.5

ax_right_angle.setLabel('left', 'Right Angle (degrees)')
ax_right_angle.setLabel('bottom', 'Time (s)')
ax_right_angle.setYRange(0, 180)

ax_left_arm_angle.setLabel('left', 'Left Arm Angle (degrees)')
ax_left_arm_angle.setLabel('bottom', 'Time (s)')
ax_left_arm_angle.setYRange(0, 180)

ax_right_arm_angle.setLabel('left', 'Right Arm Angle (degrees)')
ax_right_arm_angle.setLabel('bottom', 'Time (s)')
ax_right_arm_angle.setYRange(0, 180)

ax_hand_depth.setLabel('left', 'Hand Depth (cm)')
ax_hand_depth.setLabel('bottom', 'Time (s)')
ax_hand_depth.setYRange(0, 100)

# @func_time
def process_one_image(args,
                      img,
                      detector,
                      pose_estimator,
                      visualizer=None,
                      show_interval=0):
    """Visualize predicted keypoints (and heatmaps) of one image."""

    # predict bbox
    det_result = inference_detector(detector, img)  # 关键点检测结果
    pred_instance = det_result.pred_instances.cpu().numpy()
    bboxes = np.concatenate(
        (pred_instance.bboxes, pred_instance.scores[:, None]), axis=1)
    bboxes = bboxes[np.logical_and(pred_instance.labels == args.det_cat_id,
                                   pred_instance.scores > args.bbox_thr)]
    bboxes = bboxes[nms(bboxes, args.nms_thr), :4]

    # predict keypoints
    pose_results = inference_topdown(pose_estimator, img, bboxes)  # 姿态估计检测结果
    data_samples = merge_data_samples(pose_results)  # 将姿态估计结果合并成一个数据样本列表

    global find_angle, keypoints, left_shoulder_id, left_elbow_id, left_wrist_id,left_angle,\
        right_shoulder_id,right_elbow_id,right_wrist_id,\
        find_arm_under_angle,left_arm_to_under_angle,\
        right_arm_to_under_angle,get_3d_camera_coordinate

    # 关键点ID
    left_shoulder_id = 5
    left_elbow_id = 7
    left_wrist_id = 9
    right_shoulder_id = 6
    right_elbow_id = 8
    right_wrist_id = 10
    keypoints = pose_results[0].pred_instances.keypoints[0]
    # 取得深度数据
    def get_3d_camera_coordinate(depth_pixel, aligned_depth_frame, depth_intrin):
        x = depth_pixel[0]
        y = depth_pixel[1]
        width = aligned_depth_frame.get_width()
        height = aligned_depth_frame.get_height()

        # 确保坐标在有效范围内
        if x < 0 or x >= width or y < 0 or y >= height:
            return None, None
        dis = aligned_depth_frame.get_distance(x, y)  # 获取该像素点对应的深度
        if dis <= 0:
            # 如果深度值为0或负数，返回None
            return None, None

        camera_coordinate = rs.rs2_deproject_pixel_to_point(depth_intrin, depth_pixel, dis)
        return dis, camera_coordinate
    # 绘制直线
    def draw_line(image,p1, p2, p3):
        # 绘制直线
        cv2.line(image, tuple(p1.astype(np.int32)), tuple(p2.astype(np.int32)), (0, 255, 0), 2)
        # 绘制直线
        cv2.line(image, tuple(p2.astype(np.int32)), tuple(p3.astype(np.int32)), (0, 255, 0), 2)
    # 计算两点之间的向量
    def find_angle(p1, p2, p3):
        dis1, camera_coordinate1 = get_3d_camera_coordinate(p1, aligned_depth_frame,depth_intrin)
        dis2, camera_coordinate2 = get_3d_camera_coordinate(p2, aligned_depth_frame,depth_intrin)
        dis3, camera_coordinate3 = get_3d_camera_coordinate(p3, aligned_depth_frame,depth_intrin)

        # 检查是否有任何坐标是 None
        if camera_coordinate1 is None or camera_coordinate2 is None or camera_coordinate3 is None:
            # 如果有任何坐标是 None，则返回 None
            return None

        # 计算向量 p2p1 和 p2p3
        vector1 = np.array(camera_coordinate1) - np.array(camera_coordinate2)
        vector2 = np.array(camera_coordinate3) - np.array(camera_coordinate2)

        # 计算模长
        length1 = np.linalg.norm(vector1)
        length2 = np.linalg.norm(vector2)

        # 计算夹角
        cos_angle = np.dot(vector1,vector2)/(length1*length2)
        angle = np.arccos(cos_angle)

        # 转换弧度
        angle = np.rad2deg(angle)

        # 确保角度在 0-180 度之间
        if angle < 0:
            angle = angle + 360
        if angle > 180:
            angle = 360 - angle

        # 将角度值取小数点后2位，四舍五入
        angle = round(angle,2)

        return angle

    # 标注角度以及相关数据
    def annotate_angle(image, angle, point1, point2, text):
        # 检查 angle 是否为 None
        if angle is None:
            return
        # 标注角度
        point1_int = (round(point1[0]), round(point1[1]))
        font_scale = 0.5
        thickness = 1
        font = cv2.FONT_HERSHEY_SIMPLEX
        # 绘制角度的文本
        cv2.putText(image, f"{text}: {angle:.2f}deg", point1_int, font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)
        # 绘制手腕的关键点
        point2_int = (int(round(point2[0])), int(round(point2[1])))
        cv2.circle(image, (point2_int[0], point2_int[1]), 5, (0, 0, 255), -1)
    # 计算手臂和地面夹角
    def find_arm_under_angle(p1,p2):
        dis1, camera_coordinate1 = get_3d_camera_coordinate(p1, aligned_depth_frame, depth_intrin)
        dis2, camera_coordinate2 = get_3d_camera_coordinate(p2, aligned_depth_frame, depth_intrin)
        # 检查是否有任何坐标是 None
        if camera_coordinate1 is None or camera_coordinate2 is None:
            # 如果有任何坐标是 None，则返回 None
            return None
        # 计算向量
        vector1 = np.array(camera_coordinate1) - np.array(camera_coordinate2)
        vector2 = (0,0,1)
        # 计算模长
        length1 = np.linalg.norm(vector1)
        length2 = np.linalg.norm(vector2)
        # 计算夹角
        cos_angle = np.dot(vector1,vector2)/(length1*length2)
        angle = np.arccos(cos_angle)
        # 转换弧度
        angle = np.rad2deg(angle)

        # 确保角度在 0-180 度之间
        if angle < 0:
            angle = angle + 360
        if angle > 180:
            angle = 360 - angle

        # 将角度值取小数点后2位，四舍五入
        angle = round(angle,2)

        return angle
    # 绘制直线
    draw_line(img,keypoints[left_shoulder_id],keypoints[left_elbow_id],keypoints[left_wrist_id])
    draw_line(img,keypoints[right_shoulder_id],keypoints[right_elbow_id],keypoints[right_wrist_id])
    # 计算夹角
    left_angle = find_angle(keypoints[left_shoulder_id],keypoints[left_elbow_id],keypoints[left_wrist_id])   # 计算连续两个角度的夹角
    right_angle = find_angle(keypoints[right_shoulder_id],keypoints[right_elbow_id],keypoints[right_wrist_id])   # 计算连续两个角度的夹角
    # 标注夹角
    annotate_angle(img, right_angle, keypoints[right_elbow_id], keypoints[right_wrist_id], "Right Angle")
    annotate_angle(img, left_angle, keypoints[left_elbow_id], keypoints[left_wrist_id], "Left Angle")
    # 计算手臂与地面夹角
    left_arm_to_under_angle = find_arm_under_angle(keypoints[left_shoulder_id],keypoints[left_wrist_id])
    right_arm_to_under_angle = find_arm_under_angle(keypoints[right_shoulder_id], keypoints[right_wrist_id])
    # 标注夹角
    annotate_angle(img, left_arm_to_under_angle, keypoints[left_shoulder_id], keypoints[left_wrist_id], "Left Angle to Under")
    annotate_angle(img, right_arm_to_under_angle, keypoints[right_shoulder_id], keypoints[right_wrist_id], "Right Angle to Under")

    if isinstance(img, str):
        img = mmcv.imread(img, channel_order='rgb')

    if visualizer is not None:
        visualizer.add_datasample(
            'result',
            img,
            data_sample=data_samples,
            draw_gt=False,
            draw_heatmap=args.draw_heatmap,
            draw_bbox=args.draw_bbox,
            show_kpt_idx=args.show_kpt_idx,
            skeleton_style=args.skeleton_style,
            show=args.show,
            wait_time=show_interval,
            kpt_thr=args.kpt_thr)

    # if there is no instance detected, return None
    return data_samples.get('pred_instances', None)



def main():

    """Visualize the demo images.

    Using mmdet to detect the human.
    """
    parser = ArgumentParser()
    parser.add_argument('det_config', help='Config file for detection')
    parser.add_argument('det_checkpoint', help='Checkpoint file for detection')
    parser.add_argument('pose_config', help='Config file for pose')
    parser.add_argument('pose_checkpoint', help='Checkpoint file for pose')
    parser.add_argument(
        '--input', type=str, default='', help='Image/Video file')
    parser.add_argument(
        '--show',
        action='store_true',
        default=False,
        help='whether to show img')
    parser.add_argument(
        '--output-root',
        type=str,
        default='',
        help='root of the output img file. '
        'Default not saving the visualization images.')
    parser.add_argument(
        '--save-predictions',
        action='store_true',
        default=False,
        help='whether to save predicted results')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--det-cat-id',
        type=int,
        default=0,
        help='Category id for bounding box detection model')
    parser.add_argument(
        '--bbox-thr',
        type=float,
        default=0.3,
        help='Bounding box score threshold')
    parser.add_argument(
        '--nms-thr',
        type=float,
        default=0.3,
        help='IoU threshold for bounding box NMS')
    parser.add_argument(
        '--kpt-thr',
        type=float,
        default=0.3,
        help='Visualizing keypoint thresholds')
    parser.add_argument(
        '--draw-heatmap',
        action='store_true',
        default=False,
        help='Draw heatmap predicted by the model')
    parser.add_argument(
        '--show-kpt-idx',
        action='store_true',
        default=False,
        help='Whether to show the index of keypoints')
    parser.add_argument(
        '--skeleton-style',
        default='mmpose',
        type=str,
        choices=['mmpose', 'openpose'],
        help='Skeleton style selection')
    parser.add_argument(
        '--radius',
        type=int,
        default=3,
        help='Keypoint radius for visualization')
    parser.add_argument(
        '--thickness',
        type=int,
        default=1,
        help='Link thickness for visualization')
    parser.add_argument(
        '--show-interval', type=int, default=0, help='Sleep seconds per frame')
    parser.add_argument(
        '--alpha', type=float, default=0.8, help='The transparency of bboxes')
    parser.add_argument(
        '--draw-bbox', action='store_true', help='Draw bboxes of instances')

    assert has_mmdet, 'Please install mmdet to run the demo.'

    args = parser.parse_args()

    assert args.show or (args.output_root != '')
    assert args.input != ''
    assert args.det_config is not None
    assert args.det_checkpoint is not None

    output_file = None
    if args.output_root:
        mmengine.mkdir_or_exist(args.output_root)
        output_file = os.path.join(args.output_root,
                                   os.path.basename(args.input))
        if args.input == 'webcam':
            output_file += '.mp4'

    if args.save_predictions:
        assert args.output_root != ''
        args.pred_save_path = f'{args.output_root}/results_' \
            f'{os.path.splitext(os.path.basename(args.input))[0]}.json'

    # build detector
    detector = init_detector(
        args.det_config, args.det_checkpoint, device=args.device)
    detector.cfg = adapt_mmdet_pipeline(detector.cfg)

    # build pose estimator
    pose_estimator = init_pose_estimator(
        args.pose_config,
        args.pose_checkpoint,
        device=args.device,
        cfg_options=dict(
            model=dict(test_cfg=dict(output_heatmaps=args.draw_heatmap))))

    # build visualizer
    pose_estimator.cfg.visualizer.radius = args.radius
    pose_estimator.cfg.visualizer.alpha = args.alpha
    pose_estimator.cfg.visualizer.line_width = args.thickness
    visualizer = VISUALIZERS.build(pose_estimator.cfg.visualizer)
    # the dataset_meta is loaded from the checkpoint and
    # then pass to the model in init_pose_estimator
    visualizer.set_dataset_meta(
        pose_estimator.dataset_meta, skeleton_style=args.skeleton_style)

    if args.input == 'webcam':
        input_type = 'webcam'
    else:
        input_type = mimetypes.guess_type(args.input)[0].split('/')[0]

    if input_type == 'image':

        # inference
        pred_instances = process_one_image(args, args.input, detector,
                                           pose_estimator, visualizer)

        if args.save_predictions:
            pred_instances_list = split_instances(pred_instances)

        if output_file:
            img_vis = visualizer.get_image()
            mmcv.imwrite(mmcv.rgb2bgr(img_vis), output_file)

    # 如果输入类型是摄像头或视频，执行以下操作
    elif input_type in ['webcam', 'video']:
        # 如果输入是摄像头，则打开默认摄像头
        if args.input == 'webcam':
            # 创建一个管道对象用于配置摄像头
            pipeline = rs.pipeline()
            # 创建一个配置对象
            config = rs.config()
            length = 640
            width = 480
            fps = 60
            # 启用彩色流
            config.enable_stream(rs.stream.color, length, width, rs.format.bgr8, fps)
            # 启用深度流
            config.enable_stream(rs.stream.depth, length, width, rs.format.z16, fps)
            # config.enable_device_from_file('C:\\Users\\25158\\mmpose\\demo\\1220_134141_1.bag', False)
            # 启动管道
            pipeline.start(config)

            # 创建一个对齐对象，将深度流对齐到彩色流
            align_to = rs.stream.color
            align = rs.align(align_to)

            # 初始化帧索引
            frame_idx = 0
            pred_instances_list = []
            # 初始化时间和列表
            times = [0]
            left_angles = [0]
            right_angles = [0]
            left_arm_angles = [0]
            right_arm_angles = [0]
            right_hand_depths = [0]

            def get_aligned_images():
                frames = pipeline.wait_for_frames()  # 等待获取图像帧，获取颜色和深度的框架集
                aligned_frames = align.process(frames)  # 获取对齐帧，将深度框与颜色框对齐

                aligned_depth_frame = aligned_frames.get_depth_frame()  # 获取对齐帧中的的depth帧
                aligned_color_frame = aligned_frames.get_color_frame()  # 获取对齐帧中的的color帧

                #### 获取相机参数 ####
                depth_intrin = aligned_depth_frame.profile.as_video_stream_profile().intrinsics  # 获取深度参数（像素坐标系转相机坐标系会用到）
                color_intrin = aligned_color_frame.profile.as_video_stream_profile().intrinsics  # 获取相机内参

                #### 将images转为numpy arrays ####
                img_color = np.asanyarray(aligned_color_frame.get_data())  # RGB图
                img_depth = np.asanyarray(aligned_depth_frame.get_data())  # 深度图（默认16位）

                return color_intrin, depth_intrin, img_color, img_depth, aligned_depth_frame, aligned_color_frame

            # 定义更新函数
            def update(frame):
                # 更新时间和角度数据
                times.append(frame / 60)  # 每秒处理60帧
                left_angles.append(left_angle)
                right_angles.append(right_angle)
                left_arm_angles.append(left_arm_angle)
                right_arm_angles.append(right_arm_angle)
                right_hand_depths.append(right_hand_depth)

            try:
                # 初始化时间以及计算帧的索引
                frame_count = 0
                start_time = time.time()
                total_time = 0
                while True:
                    global aligned_depth_frame
                    global depth_intrin

                    color_intrin, depth_intrin, img_color, img_depth, aligned_depth_frame, aligned_color_frame = get_aligned_images()  # 获取对齐图像与相机参数
                    frame_idx += 1
                    #  计算帧的时间
                    frame_count += 1
                    if frame_count == 10:
                        current_time = time.time()
                        total_time = current_time - start_time
                        print(f"Time for 10 frames: {total_time:.6f} seconds")
                        # 重置帧计数器和开始时间
                        frame_count = 0
                        start_time = time.time()

                    #### 将images转为numpy arrays ####
                    img_color = np.asanyarray(aligned_color_frame.get_data())  # RGB图
                    img_depth = np.asanyarray(aligned_depth_frame.get_data())  # 深度图（默认16位）

                    # topdown pose estimation   不使用原本可视化图像，舍去多余绘制点
                    pred_instances = process_one_image(args, img_color, detector, pose_estimator, visualizer=None,
                                                       show_interval=0)  # 短暂的暂停时间（用于显示）

                    # 将当前帧的预测结果保存到列表中
                    pred_instances_list.append(
                        dict(
                            frame_id=frame_idx,
                            instances=split_instances(pred_instances)))


                    # 更新值
                    left_angle = find_angle( keypoints[left_shoulder_id], keypoints[left_elbow_id],
                                            keypoints[left_wrist_id])
                    if left_angle is  None :
                        left_angle = np.nan
                    right_angle = find_angle( keypoints[right_shoulder_id], keypoints[right_elbow_id],
                                             keypoints[right_wrist_id])
                    if right_angle is  None :
                        right_angle = np.nan
                    left_arm_angle = find_arm_under_angle(keypoints[left_shoulder_id],
                                                                   keypoints[left_wrist_id])
                    if left_arm_angle is  None :
                        left_arm_angle = np.nan

                    right_arm_angle = find_arm_under_angle(keypoints[right_shoulder_id],
                                                                    keypoints[right_wrist_id])
                    if right_arm_angle is  None :
                        right_arm_angle = np.nan
                    dis, hand_coordinate = get_3d_camera_coordinate(keypoints[right_wrist_id],
                                                                    aligned_depth_frame, depth_intrin)
                    if hand_coordinate is  None or dis is None:
                        right_hand_depth = np.nan
                    else:
                        right_hand_depth = hand_coordinate[1]*100
                        right_hand_depth = round(right_hand_depth,2)

                    # 清洗数组
                    left_angles[left_angles == 0] = np.nan
                    right_angles[right_angles == 0] = np.nan
                    left_arm_angles[left_arm_angles == 0] = np.nan
                    right_arm_angles[right_arm_angles == 0] = np.nan
                    right_hand_depths[right_hand_depths == 0] = np.nan

                    # 初始化存储字典的列表
                    data_list = []
                    # 创建一个新的字典来保存当前的数据点
                    data_point = {
                        'time': times[-1],
                        'left_angle': left_angles[-1],
                        'right_angle': right_angles[-1],
                        'left_arm_angle': left_arm_angles[-1],
                        'right_arm_angle': right_arm_angles[-1],
                        'right_hand_depth': right_hand_depths[-1]
                    }
                    # 将字典添加到列表中
                    data_list.append(data_point)

                    # 如果数据点过多，可以移除旧的数据点
                    if len(times) > 10:
                        times.pop(0)
                        left_angles.pop(0)
                        right_angles.pop(0)
                        left_arm_angles.pop(0)
                        right_arm_angles.pop(0)
                        right_hand_depths.pop(0)

                    # 更新图表
                    update(frame_idx)  # 假设frame_idx是当前帧的索引
                    # 将图像从 BGR 转换为 RGB
                    img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
                    # 旋转图像90度
                    img_color = cv2.rotate(img_color, cv2.ROTATE_90_CLOCKWISE)
                    # 设置图像项的图像数据
                    img_item.setImage(img_color)

                    # 绘制图表
                    ax_left_angle.plot(times, left_angles, pen=None, symbol='o', symbolSize=4,
                                           name='Left Angle', line=None)
                    ax_right_angle.plot(times, right_angles, pen=None, symbol='o', symbolSize=4,
                                            name='Right Angle', line=None)
                    ax_left_arm_angle.plot(times, left_arm_angles, pen=None, symbol='o', symbolSize=4,
                                               name='Left Arm Angle', line=None)
                    ax_right_arm_angle.plot(times, right_arm_angles, pen=None, symbol='o', symbolSize=4,
                                                name='Right Arm Angle', line=None)
                    ax_hand_depth.plot(times, right_hand_depths,pen=None,  symbol='o', symbolSize=4,
                                           name='Hand Depth', line=None)
                    # 显示
                    win.show()

                    # 计算当前时间与开始时间的差值
                    current_time = time.time()
                    elapsed_time = current_time - start_time
                    # 检查是否已经超过1秒
                    if elapsed_time >= 0.999:
                        # 清除表格中数据点
                        ax_left_angle.clearPlots()
                        ax_right_angle.clearPlots()
                        ax_left_arm_angle.clearPlots()
                        ax_right_arm_angle.clearPlots()
                        ax_hand_depth.clearPlots()

                    # 开始应用的主循环
                    app.processEvents()

            finally:
                # 停止管道
                pipeline.stop()
    else:
        args.save_predictions = False
        raise ValueError(
            f'file {os.path.basename(args.input)} has invalid format.')

    if args.save_predictions:
        with open(args.pred_save_path, 'w') as f:
            json.dump(
                dict(
                    meta_info=pose_estimator.dataset_meta,
                    instance_info=pred_instances_list),
                f,
                indent='\t')
        print(f'predictions have been saved at {args.pred_save_path}')

    if output_file:
        input_type = input_type.replace('webcam', 'video')
        print_log(
            f'the output {input_type} has been saved at {output_file}',
            logger='current',
            level=logging.INFO)

if __name__ == '__main__':
    main()