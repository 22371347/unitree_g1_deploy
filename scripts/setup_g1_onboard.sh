#!/usr/bin/env bash
# =============================================================================
# 新 G1 板载机（Jetson / aarch64 / Ubuntu 20.04）一键配置：依赖 → SDK → g1_ctrl
#
# 前置：PC 侧已把下面两个目录 scp 到机器人（GitHub 在机器人上通常不通）：
#   ~/pkg/unitree_sdk2      （本地 ~/g1_ws/unitree_sdk2）
#   ~/wu/deploy             （本地 ~/g1_ws/unitree_rl_mjlab/deploy，不含 build 与 x64 onnxruntime）
#
# 用法：
#   bash setup_g1_onboard.sh --sdk ~/pkg/unitree_sdk2 --deploy ~/wu/deploy
#   只跑某几步：  --only apt | --only sdk | --only ctrl
#   跳过 apt：    --skip-apt
# =============================================================================
set -euo pipefail

SDK_DIR="$HOME/pkg/unitree_sdk2"
DEPLOY_DIR="$HOME/wu/deploy"
INSTALL_PREFIX="/opt/unitree_robotics"
ONLY=""
SKIP_APT=0

while [ $# -gt 0 ]; do
  case "$1" in
    --sdk) SDK_DIR="$2"; shift 2 ;;
    --deploy) DEPLOY_DIR="$2"; shift 2 ;;
    --prefix) INSTALL_PREFIX="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --skip-apt) SKIP_APT=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "未知参数: $1"; exit 1 ;;
  esac
done

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }

# --------------------------------------------------------------- 1. apt 依赖
do_apt() {
  step "1/3 安装编译依赖 (apt)"
  sudo apt-get update || info "[WARN] apt update 有报错，若依赖已装可继续"
  sudo apt-get install -y \
    build-essential cmake git \
    libyaml-cpp-dev libeigen3-dev libboost-all-dev libspdlog-dev libfmt-dev zlib1g-dev \
    tmux rsync pkg-config
  info "依赖安装完成"
}

# ---------------------------------------------------------------- 2. SDK
do_sdk() {
  step "2/3 编译安装 unitree_sdk2 → ${INSTALL_PREFIX}"
  [ -d "$SDK_DIR" ] || { echo "[FATAL] 找不到 SDK 源码: $SDK_DIR"; exit 1; }

  # SDK 自带 thirdparty/lib/<arch>/libddsc.so、libddscxx.so → 无需源码编译 cyclonedds
  arch="$(uname -m)"
  if [ ! -e "$SDK_DIR/thirdparty/lib/$arch/libunitree_sdk2.a" ] && \
     [ ! -e "$SDK_DIR/thirdparty/lib/$arch/libddsc.so" ]; then
    echo "[FATAL] thirdparty/lib/$arch 里没有预编译 DDS 库，检查拷贝是否完整"
    echo "        需要: libddsc.so libddscxx.so (+ libddsc.so.0 libddscxx.so.0)"
    exit 1
  fi
  info "使用预编译 DDS: $SDK_DIR/thirdparty/lib/$arch"

  cmake -S "$SDK_DIR" -B "$SDK_DIR/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX" \
        -DBUILD_EXAMPLES=ON
  cmake --build "$SDK_DIR/build" -j"$(nproc)"
  sudo cmake --install "$SDK_DIR/build"
  sudo ldconfig

  step "SDK 验证"
  ls -1 "$INSTALL_PREFIX/lib" | sed 's/^/    /'
  [ -e "$INSTALL_PREFIX/include/unitree/robot/channel/channel_factory.hpp" ] \
    && info "头文件 OK" || { echo "[FATAL] 头文件缺失"; exit 1; }
  info "完成。若 g1_ctrl 链接时报找不到 ddsc/ddscxx，执行 sudo ldconfig 再试"
}

# ------------------------------------------------------------- 3. g1_ctrl
do_ctrl() {
  step "3/3 编译 g1_ctrl"
  [ -d "$DEPLOY_DIR/robots/g1" ] || { echo "[FATAL] 找不到 $DEPLOY_DIR/robots/g1"; exit 1; }
  [ -d "$DEPLOY_DIR/thirdparty/onnxruntime-linux-aarch64-1.22.0" ] || {
    echo "[FATAL] 缺 deploy/thirdparty/onnxruntime-linux-aarch64-1.22.0（aarch64 必须这个）"; exit 1; }

  cd "$DEPLOY_DIR/robots/g1"
  rm -rf build && mkdir -p build && cd build
  cmake ..
  make -j"$(nproc)"

  step "二进制验证"
  ldd ./g1_ctrl | grep -Ei 'onnxruntime|ddsc|unitree|yaml|boost' | sed 's/^/    /'
  ./g1_ctrl --help 2>&1 | head -5 || true
  info "OK: $DEPLOY_DIR/robots/g1/build/g1_ctrl"
  info "运行前记得：机器人悬挂 + 手柄 L2+R2 进 debug mode"
}

case "$ONLY" in
  apt)  do_apt ;;
  sdk)  do_sdk ;;
  ctrl) do_ctrl ;;
  "")   [ "$SKIP_APT" -eq 1 ] || do_apt; do_sdk; do_ctrl ;;
  *) echo "--only 只支持 apt|sdk|ctrl"; exit 1 ;;
esac

printf '\n\033[1;32m=== 全部步骤完成 ===\033[0m\n'
