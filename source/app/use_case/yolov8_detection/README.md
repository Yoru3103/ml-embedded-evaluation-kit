# YOLOv8 integration

## 统一 CLI 使用指南

这个固件目录供两个用例共用。选择对应指南查看预设、模型来源、首次运行和本地配置。

- [手势检测](../../../../docs/sections/gesture_all_deployment.md#统一-cli-使用指南)支持 10 类静态模型和 33 类摄像头模型。
- [COCO 检测](../../../../resources/coco_detection/README.md#统一-cli-使用指南)支持 80 类静态图片和摄像头检测。

> 下文为共用的 C++ 前后处理、摄像头 HAL 和 CMake 选项说明。

The MLEK-independent YOLOv8 pre-processing and post-processing API is kept in
`source/lib/mlek/use_case/yolov8_detection`.

The application supports both TFLM/TFLite and ExecuTorch. It accepts a
single-output YOLOv8 export ([1, 4 + classes, boxes] or its transposed form)
and the three/four-output DFL exports used by the Ethos-U pipeline.

The model, input image directory/file and labels are supplied through CMake
options. Labels can be an Ultralytics YAML file or a text file containing one
class name per line. The configured class count must match the label count.

With `FVP_VSI_ENABLED=ON`, `yolov8_detection_CAMERA_INPUT` defaults to `ON` and
frames come from the camera HAL instead of the generated samples. On MPS4,
`yolov8_detection_BUTTON_CAPTURE` also defaults to `ON`: press user button 0
(KEY0) to capture one RGB frame, run detection, and display the image, boxes and
labels. The result remains on the LCD until the next KEY0 press. A held button
must be released before another press is accepted; KEY1 is ignored.

Start the Windows VSI video server before the FVP and use the same `v_path` and
`VSI_VIDEO_HOST` configuration as the image-classification camera demonstration.
Enable the FVP board visualization to access its buttons, and enable the HDLCD
visualization to see the result. The default gesture model requests 320x320 RGB888
frames (307200 bytes); the camera server derives the resolution from the model.
Configure `yolov8_detection_OBB=OFF` for this ordinary gesture detector; rotated
QR-code models use their own OBB configuration.

Set `yolov8_detection_CAMERA_INPUT=OFF` and
`yolov8_detection_BUTTON_CAPTURE=OFF` to retain batch inference over generated
samples. Camera input with button capture disabled requests frames continuously.

For generated samples, `-Dyolov8_detection_IMAGE_RESIZE_MODE=letterbox`
preserves the full image with centered padding at pixel value 114. Select a
model calibrated with `--preprocessing letterbox` and start the
[VSI server](../../../../scripts/vsi/README.md) with `--resize-mode letterbox`
for the equivalent camera framing. The default resize mode for both paths is
`crop`. The LCD displays the prepared image and draws detections in its coordinates.
