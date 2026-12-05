# libaxera

基于 C++23 的爱芯元智（Axera）AX650 系列 SoC（`aarch64-linux-gnu`）供应商 MSP SDK（V3.6.2）现代封装库。

`libaxera` 将底层 C 风格 `ax_*` / `libax_*.so` 接口封装为模块化、类型安全的 C++23 组件，以 RAII 管理硬件与内存资源生命周期，使用 `std::expected` 统一表达错误与状态转换，并通过强类型与构造期不变量消除常见 C API 误用。

## 特性概览

- **现代 C++23 接口**：全面采用 `std::expected`、`std::span`、强类型枚举与构造期校验，无异常穿越 C ABI 边界。
- **确定性资源管理（RAII）**：进程级模块初始化租约（`Sys::acquire()` 等）、CMM 物理内存缓冲（`CachedBuffer` / `UncachedBuffer`）、内存池（`Pool` / `Block`）与编解码通道均在析构时按依赖逆序自动释放。
- **Crate 风格模块化组织**：每个硬件子系统独立为一个 crate，头文件位于 `src/axera/<crate>/`，并自带 `tests/` 与 `examples/`；构建系统自动发现并编译所有示例，确保示例不会随代码演进失效。
- **交叉编译工具链**：基于 macOS 宿主机 LLVM (`clang++` + `ld.lld`) 与目标板 sysroot 进行 `aarch64-linux-gnu` 交叉编译。

## 模块（Crates）结构

所有模块源码位于 [`crates/`](crates/) 目录下：

| Crate | CMake 目标 | 说明 |
| --- | --- | --- |
| `sys` | `axera_sys` | 系统初始化（`Sys`）、CMM 物理内存分配与缓存/非缓存 CPU 映射（`CachedBuffer` / `UncachedBuffer`）、模块绑定（`link`/`unlink`）、PTS 时钟与状态码解析 |
| `pool` | `axera_pool` | 基于 CMM 的公共/私有缓存池（`Pool`）与块管理（`Block`） |
| `frame` | `axera_frame` | 像素格式（`PixelFormat`）、对齐步长与图像布局（`ImageLayout`）、帧对象（`Frame`）及 SDK 结构体互操作 |
| `engine` | `axera_engine` | NPU 运行时（`Npu`）、模型加载（`Model`）、推理上下文（`ModelContext`）与张量视图（`TensorView`） |
| `ivps` | `axera_ivps` | 图像/视频处理子系统（`Ivps`、`Group`），支持缩放、色彩空间转换（CSC）、OSD 叠加与鱼眼畸变校正（GDC） |
| `ive` | `axera_ive` | 智能视觉引擎（`Ive`），提供硬件加速边缘检测、连通域分析、矩阵乘法等算子 |
| `venc` | `axera_venc` | 视频与图像硬件编码（`Venc`、`VideoChannel`、`JpegChannel`），支持 H.264 / H.265 / MJPEG / JPEG、多种码控（CBR/VBR/AVBR/CVBR/FixedQp）、ROI、QpMap 与 EXIF |
| `vdec` | `axera_vdec` | 视频与图像硬件解码（`Vdec`、`Group`、`Channel`、`Decoded`） |
| `mipi` | `axera_mipi` | MIPI CSI/DSI 接收器配置（`Mipi`） |
| `vin` | `axera_vin` | 视频输入（`Vin`）管道、Pipe/Channel 配置与原始图像采集 |
| `isp` | `axera_isp` | 图像信号处理器（`Isp`）、3A/IQ 调优控制及 Sensor / 镜头 / 光圈驱动接口 |
| `dma` | `axera_dma` | 硬件 DMA 通道（`DimChannel`、`XorChannel`），支持矩形块拷贝（`BoxCopy`）与异或校验 |
| `dsp` | `axera_dsp` | DSP 核心与固件加载（`Core`、`Firmware`）及 DSP CV / DFT 加速算子 |
| `integration` | `axera_integration` | 跨模块集成辅助工具与端到端示例（NPU 流水线、视频转码、DSP 卸载、DMA 中转、解码后接 IVE 等） |

## 环境要求

本项目仅支持针对 `aarch64-linux-gnu` 的交叉编译（[`CMakeLists.txt`](CMakeLists.txt) 会拒绝原生宿主机构建）：

- **构建工具**：CMake >= 4.0、Ninja、C++23 编译器
- **宿主机工具链（macOS 示例）**：LLVM (`clang` / `clang++` / `llvm-ar` 等) 与 `ld.lld`
  ```bash
  brew install llvm lld
  ```
- **目标 Sysroot（`TALOS_SYSROOT`）**：包含目标系统根文件系统及位于 `/soc` 下的 Axera MSP V3.6.2 SDK（`/soc/include/ax_*.h` 与 `/soc/lib/libax_*.so`），以及 `libexif` 等运行时依赖。

## 构建与测试

### 1. 使用 Talos 构建（推荐）

```bash
export TALOS_SYSROOT=/path/to/sysroots/ax650n
talos build --cross
```

### 2. 使用 CMake 直接交叉编译

```bash
export TALOS_SYSROOT=/path/to/sysroots/ax650n

cmake -B build-cross -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu-clang.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DTALOS_BUILD_TESTING=ON

cmake --build build-cross
```

如需指定宿主机 LLVM / LLD 路径，可设置环境变量：
- `TALOS_LLVM_ROOT`（默认自动探测 Homebrew `llvm`）
- `TALOS_LLD_ROOT`（默认自动探测 Homebrew `lld`）

### 3. 测试与基准测试

开启 `-DTALOS_BUILD_TESTING=ON` 后，构建系统会自动使用 [`3dparty/`](3dparty/) 中内置的 GoogleTest (`v1.17.0`) 与 Google Benchmark (`v1.9.5`) 编译各 crate 的 `tests/*_test.cpp` 与 `benches/*_bench.cpp`。所有可执行产物（测试、示例与共享库）均输出至 `build-cross/bin`（或安装目录），需部署至 AX650 开发板运行。

板端若需通过 macOS USB 网卡共享网络，可使用辅助脚本：

```bash
sudo scripts/mac-share-net.sh up
```

## 快速示例

以 CMM 缓存一致性往返为例（完整代码见 [`crates/sys/examples/cmm_roundtrip.cpp`](crates/sys/examples/cmm_roundtrip.cpp)）：

```cpp
#include <axera/sys/cmm.hpp>
#include <axera/sys/sys.hpp>

auto sys = axera::Sys::acquire();
if (!sys) {
    return std::unexpected(sys.error());
}

auto dma = axera::UncachedBuffer::allocate(*sys, 4U << 20U, "example");
if (!dma) {
    return std::unexpected(dma.error());
}

auto cpu = dma->map<axera::Caching::cached>();
if (!cpu) {
    return std::unexpected(cpu.error());
}

std::ranges::fill(cpu->bytes(), std::byte{0xFE});
if (auto ok = cpu->flush(); !ok) {
    return std::unexpected(ok.error());
}
```

更多端到端用法可参考各 crate 的 `examples/` 目录，例如：
- NPU 模型推理：[`crates/engine/examples/infer.cpp`](crates/engine/examples/infer.cpp)
- 相机图像 -> IVPS 缩放转换 -> NPU 零拷贝推理流水线：[`crates/integration/examples/npu_pipeline.cpp`](crates/integration/examples/npu_pipeline.cpp)
- 视频解码与转码：[`crates/integration/examples/transcode.cpp`](crates/integration/examples/transcode.cpp)

## 许可证

本项目基于 **GNU Affero General Public License v3.0 (AGPL-3.0)** 开源，详见 [LICENSE](LICENSE)。
