# SeetheTruth Android

## 完整版 APK

在仓库根目录使用 Node.js 22.12+、JDK 17 或 21、Gradle 8.11.1 和 Android SDK 35 构建。

```sh
npm ci --prefix portal
npm ci --prefix android/full --ignore-scripts
gradle -p android :full:assembleDebug
```

安装 `android/full/build/outputs/apk/debug/full-debug.apk`。应用名为 SeetheTruth，包名为 `io.github.qesire.seethetruth`。最低系统为 Android 8，建议使用已更新的 Android System WebView。Debug APK 适合内部测试。不同密钥签名的 APK 无法互相覆盖，卸载会清除本机记录，请先导出。

1.1.0 提供并排安装方式，运行 `gradle -p android -PparallelInstall :full:assembleDebug`。应用显示为 SeetheTruth 1.1，使用独立包名 `io.github.qesire.seethetruth.preview11`。保留旧版即可继续访问原记录。需要迁移的工作台工程与论文记录可在旧版导出后到新版导入。阅读状态仍按各应用单独保存。

打开底栏的「全部工具」，搜索 Wan，点「Wan 第五讲 · 文本交叉注意力」。这里可接着第四讲的同一输入修改视频或文本，点开权重矩阵，并把整张图送到工作台复算。

- 默认打开研究门户。底栏可直接进入教学中心、积木工作台或「全部工具」。目录支持按中文名、英文名和路径搜索。
- `portal/scripts/android-full.mjs` 在独立目录构建完整门户，并取用共享发布清单中全部网页资源。应用沿用网页路径，在同一 HTTPS 来源内处理目录索引、公式字体、计算图交接和本地论文记录。没有申请联网权限或整盘存储权限。外部链接由系统浏览器打开。
- 打开「模型全息图与源码解析」，选择本机 Python 源文件或仓库 ZIP。应用在独立 Web Worker 中用 Pyodide 执行仓库原有的 `atlas_parser.py`，仅读取所选代码的语法树。压缩包限 32 MiB，解压的 Python 文件合计限 32 MiB，最多 800 个文件，每个不超过 2 MB。手机上采用系统文件选择器，电脑本地路径与直接克隆远程仓库仍需桌面服务。
- 工作台可保存工程和导出受支持的 NumPy、PyTorch 代码。导出的脚本在相应 Python 环境运行。模型训练、GPU 采集和外部研究工具仍在原环境执行。将它们生成的记录导入手机即可查阅。导出单个文件上限为 32 MiB。
- 安装 Python Playwright 和 Chromium 后，在仓库根目录执行 `python portal/tests/browser_android_full.py`。可设置 `FULL_APK` 和 `CHROMIUM` 自选路径。验收从 APK 读取资源，检查站内页面、源码解析、工作台重算和论文记录。浏览器测试模拟文件选择与保存，系统文件选择器和原生导航需在 Android 设备上验证。

## 独立教学版 APK

这是 SeetheTruth 的纯教学 Android 版本，不是桌面模型开发平台移植。

**统一课程入口（2026-10-21）**：Android 默认打开 [共享教学中心](../teaching.html)，它与 PC 读取相同的 [teaching_curriculum.js](../teaching_curriculum.js) 和数学计算模块。旧 `android_teaching.html` 保留兼容入口。无需维护两份知识卡，新增/修改课程随下次 APK 构建同步。详见 [双端同步设计](../docs/teaching-crossplatform.md)。

**收录**：Learning Studio 课程与积木解释（包括图像、音频、视频、语言模型）、论文知识卡、模型架构成本取舍，以及 DeepInfer Worker/KV/Scheduler 等浏览器交互教学页。

**不收录**：PyTorch/NumPy 程序导出、文件上传或保存、源代码分析服务器、模型权重、GPU 推理、实验产物、训练结果。JavaScript 的小规模数学演示是课程内容，不代表实际运行 DeepInfer。

### 教学版自动构建 / 下载 APK

GitHub Actions 工作流 [Android teaching APK](../.github/workflows/android-teaching-apk.yml) 在 PR 和 main 更新后执行：

- Android Gradle Plugin 8.9.2、Gradle 8.11.1、Java 17、Android SDK 35。
- 构建 `android/app/build/outputs/apk/debug/app-debug.apk`，校验 APK ZIP、静态 HTML/JS 存在及不可携带 .py 或模型权重。
- 工件名：`seethetruth-android-teaching-debug-apk`，在对应工作流运行的 Artifacts 下载。
- Debug APK 由 Android 工具自动签名，只适合内部安装测试。正式对外发布需应用签名、版本管理和 Android 真机/模拟器回归。

### 教学版本地构建

在已安装 Android SDK 35 和 Java 17 的机器上执行：

```bash
gradle -p android :app:assembleDebug
```

### Wan 课堂 · 第四讲

在仓库根目录使用 Node.js 22.12 或更新版本安装门户依赖，再启用 Wan 课堂构建。

```bash
npm ci --prefix portal
gradle -p android -PwanLessons :app:assembleDebug
```

安装 `android/app/build/outputs/apk/debug/app-debug.apk`，打开「SeetheTruth · Wan 课堂」，点「进入第四讲」。这个调试包使用独立包名 `io.github.qesire.seethetruth.teaching.wan`，可与普通教学版共存。最低系统为 Android 8，请使用较新的 Android System WebView。

试着将观察位置改为 2，再把输入切换为「整行平移」。此时权重不变，残差总变化为 +2。恢复示例后可逐节点查看张量，或将改动后的图交给积木工作台重算。

构建脚本从门户源码生成两讲，提取计算引擎和带公式字体的样式，按 `static_asset_policy.json` 中的 `androidWanAssets` 增加四个资源。网页构建目录独立。普通构建无需 Node.js，继续使用原始教学中心和默认资产清单。两种构建共用 APK 输出路径。

安装 Python Playwright 和 Chromium 后可运行 `python portal/tests/browser_android_wan.py`。测试直接读取打包后的资源，检查窄屏阅读、计算结果和工作台交接。设置 `WAN_APK` 可指定其他 APK 路径。系统栏、手势返回和 WebView 版本兼容性仍需在 Android 设备上验证。

**离线设计**：WebViewAssetLoader 从 APK 加载 HTTPS 同源离线静态资源；应用 Manifest 不声明 INTERNET 权限，不运行服务器。外部论文链接仅在用户点击后交给系统浏览器。WebView 禁止文件访问、上传与下载，不暴露 JavaScriptInterface。课程页通过 `android_teaching_mode.js` 隐藏桌面的导出/导入控件并优化移动端布局。

**资产策略**：由 [显式审核清单](teaching-assets.txt) 精确选择离线 HTML/JS/CSS 资源；`node tests/android_asset_manifest_contracts.js` 检查直接网页依赖，APK CI 校验真实 APK assets 与清单完全一致，不允许根目录通配收集。Python 服务、模型权重等不进入 APK。

**当前代码隔离边界**：共享的积木课堂 HTML 仍静态引用桌面 NumPy/PyTorch JavaScript 编译器，因此若干编译器脚本在清单中，仅用于维持同源页面依赖完整性；Android UI 与原生 WebView 禁止导入、导出和文件下载。后续应把课堂运行脚本与桌面编辑器导出脚本真正拆包。

**已知限制**：主积木画布原本为桌面交互设计，小屏设备的连线精度/拖拽体验仍需 Android 设备手势验收。Android APK 是否真正构建成功，请以 CI 为准，而不是仅凭源码文件存在。
