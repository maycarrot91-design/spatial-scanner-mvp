# SpatialScannerAR (Android ARCore Native Client)

原生 Kotlin + ARCore + OkHttp 实时 6DoF 扫描客户端，直接配合 `realtime_server.py` (`/ws/ingest`) 使用。

## 相比手机浏览器版本的优势
- **真实 6DoF 惯导位姿 + 米制尺度**：ARCore 融合陀螺仪/加速度计，走动、白墙、转角不飘不丢。
- **不弹 HTTPS 警告、不卡顿、不断流**：原生 OkHttp 长连接 + 自动重连 + 单帧背压，60fps 实时相机取景 + 青色特征点云反馈。
- **原生常亮防熄屏**，无浏览器 WebGL 与定时器节流。

## 打开与运行（Android Studio）
1. 先在电脑终端启动服务端：
   ```bash
   cd /home/zenless/下载/spatial-scanner-mvp
   .venv/bin/python realtime_server.py
   ```
2. 用 **Android Studio** 打开目录：`mobile/android-arcore/`
   - 已预置 `local.properties` 指向 `/home/zenless/Android/Sdk`。
   - 工程默认使用 `compileSdk = 34`；你本机目前已安装 `android-37.0` 和 `build-tools 36.0.0`，第一次打开时 Android Studio 会自动提示下载 `SDK Platform 34`（或你也可以在 `app/build.gradle.kts` 里把 `compileSdk` 改为当前已安装的稳定版本）。
3. 手机开启「开发者选项 → USB 调试」连接电脑，点击 **Run (▶)** 安装到支持 ARCore 的安卓手机（建议手机同时安装「Google Play Services for AR」）。
4. 确保手机与电脑在同一 Wi-Fi，App 中默认已填 `https://192.168.10.31:8443`（会自动记住你改过的地址）。
5. 等待左上角变为 **`ARCore: TRACKING`**（画面上出现青色特征点）后，点 **Start Scan** 缓慢绕房间走动；电脑浏览器打开 `https://192.168.10.31:8443/` 可大屏实时观看 3D 建模。
6. 扫完点 **Export GLB** 导出模型，或点 **Reset** 重新开始。

> 说明：`StreamClient.kt` 为局域网调试默认信任 `realtime_server.py` 生成的自签名证书；`camera.pose` 与 `camera.imageIntrinsics` 均保持与 `acquireCameraImage()` 传感器原始坐标系一致，竖屏/横屏握持均可正常推流。
