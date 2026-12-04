#!/usr/bin/env bash
# =============================================================================
# 新 G1 板载计算机（Jetson）环境自检 —— 只读，不修改系统
#
# 用法（在机器人上）:
#   scp scripts/check_g1_env.sh unitree@192.168.123.164:~/
#   ssh unitree@192.168.123.164 'bash ~/check_g1_env.sh'
#
# 判据：最后会打印 OK / WARN / MISS 清单，MISS 项对应今晚指南里的待装项。
# =============================================================================
set -u

OK=(); WARN=(); MISS=()
ok()   { OK+=("$1");   printf '  [ OK ] %s\n' "$1"; }
warn() { WARN+=("$1"); printf '  [WARN] %s\n' "$1"; }
miss() { MISS+=("$1"); printf '  [MISS] %s\n' "$1"; }
has()  { command -v "$1" >/dev/null 2>&1; }
sec()  { printf '\n=== %s ===\n' "$1"; }

# ---------------------------------------------------------------- 1. 系统信息
sec "1. 系统 / 硬件"
printf '  hostname : %s\n' "$(hostname)"
printf '  arch     : %s\n' "$(uname -m)"
printf '  kernel   : %s\n' "$(uname -r)"
printf '  distro   : %s\n' "$( (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") || echo unknown)"
printf '  cpu      : %s cores\n' "$(nproc)"
printf '  mem      : %s\n' "$(free -h 2>/dev/null | awk '/^Mem:/{print $2" total, "$7" avail"}')"
printf '  model    : %s\n' "$(tr -d '\0' </proc/device-tree/model 2>/dev/null || echo n/a)"
[ "$(uname -m)" = "aarch64" ] && ok "aarch64 (可直用 deploy 内 aarch64 onnxruntime)" \
                               || warn "非 aarch64（$(uname -m)），检查 onnxruntime 架构是否匹配"

sec "2. 磁盘（miniconda 约需 2~3 GB，图像集另留 5 GB）"
df -h "$HOME" /opt 2>/dev/null | sed 's/^/  /'
avail_gb=$(df -BG --output=avail "$HOME" 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "${avail_gb:-}" ]; then
  if [ "$avail_gb" -ge 8 ]; then ok "HOME 剩余 ${avail_gb}G"
  elif [ "$avail_gb" -ge 4 ]; then warn "HOME 仅剩 ${avail_gb}G，conda 环境建议装到外置盘"
  else miss "HOME 仅剩 ${avail_gb}G —— 先清理或接外置 SSD"; fi
fi

# ------------------------------------------------------------------ 3. 网络
sec "3. 网络"
ip -brief addr 2>/dev/null | sed 's/^/  /'
for ip in 192.168.123.164 192.168.123.222 192.168.123.161; do
  if ping -c1 -W1 "$ip" >/dev/null 2>&1; then ok "可 ping $ip"; fi
done
if timeout 5 curl -sI https://mirrors.tuna.tsinghua.edu.cn >/dev/null 2>&1; then
  ok "可访问清华镜像源"
elif timeout 5 curl -sI https://www.baidu.com >/dev/null 2>&1; then
  warn "能上公网但清华源慢 —— 换源或离线安装"
else
  warn "板载机无外网 —— 所有软件必须 PC 侧先下载好再 scp"
fi

# ------------------------------------------------------------- 4. 编译工具链
sec "4. 工具链"
for c in cmake g++ make git python3 pip3 rsync wget; do
  if has "$c"; then ok "$c: $($c --version 2>/dev/null | head -1)"; else miss "$c"; fi
done

sec "5. 编译/运行依赖 (apt)"
need_pkgs="libyaml-cpp-dev libeigen3-dev libboost-all-dev libspdlog-dev libfmt-dev zlib1g-dev"
for p in $need_pkgs; do
  if dpkg -s "$p" >/dev/null 2>&1; then ok "$p"; else miss "$p"; fi
done

# ------------------------------------------------------------- 6. Unitree SDK
sec "6. unitree_sdk2 (/opt/unitree_robotics)"
if [ -d /opt/unitree_robotics ]; then
  ok "/opt/unitree_robotics 存在"
  ls /opt/unitree_robotics/lib 2>/dev/null | sed 's/^/    /'
  for f in libunitree_sdk2.a libddsc.so libddscxx.so; do
    [ -e "/opt/unitree_robotics/lib/$f" ] && ok "lib/$f" || miss "/opt/unitree_robotics/lib/$f"
  done
  [ -e /opt/unitree_robotics/include/unitree/robot/channel/channel_factory.hpp ] \
    && ok "头文件齐全" || miss "SDK 头文件不全（重装）"
else
  miss "/opt/unitree_robotics（今晚第 3 步装）"
fi

# ---------------------------------------------------------------- 7. conda
sec "7. conda"
if has conda; then
  ok "conda: $(conda --version 2>/dev/null)"
  conda env list 2>/dev/null | sed 's/^/    /'
elif [ -x "$HOME/miniconda3/bin/conda" ]; then
  warn "conda 已装但未 init，需 source ~/.bashrc"
else
  miss "conda（今晚第 4 步装）"
fi

# ------------------------------------------------------------ 8. 深度相机
sec "8. 深度相机 (RealSense)"
if has lsusb; then
  if lsusb | grep -qi '8086'; then
    ok "USB 上存在 Intel 设备:"; lsusb | grep -i '8086' | sed 's/^/    /'
    if has lsusb && lsusb -t 2>/dev/null | grep -qi '5000M'; then ok "USB3 链路 (5000M)"; \
      else warn "未见 USB3 速率，可能是 2.0 线/口 → 降分辨率或用短 USB3 线"; fi
  else
    miss "lsusb 未发现 Intel(8086) 设备 —— 相机未插/未上电/USB 线问题"
  fi
else
  warn "无 lsusb 命令"
fi
if has rs-enumerate-devices; then
  ok "rs-enumerate-devices 可用:"; timeout 20 rs-enumerate-devices -s 2>&1 | sed 's/^/    /' | head -20
else
  miss "rs-enumerate-devices（librealsense2-utils 未装 → 指南分支 B/C）"
fi
if python3 -c 'import pyrealsense2 as rs' >/dev/null 2>&1; then
  ok "python3 pyrealsense2: $(python3 -c 'import pyrealsense2 as rs;print(rs.__version__)')"
else
  miss "python3 pyrealsense2（指南分支 B/C）"
fi
[ -e /etc/udev/rules.d/99-realsense-libusb.rules ] && ok "udev 规则已装" || warn "无 99-realsense-libusb.rules（非 root 打开相机可能 Permission denied）"

# -------------------------------------------------------------- 9. 其它
sec "9. 其它"
has tmux && ok "tmux" || warn "无 tmux（建议装，避免 SSH 断线杀进程）"
has rsync && ok "rsync" || warn "无 rsync（回传图像集会用 scp 代替）"
[ -d "$HOME/wu/deploy" ] && ok "已有 ~/wu/deploy" || warn "尚未传部署目录"
[ -d "$HOME/pkg" ] && ls "$HOME/pkg" | sed 's/^/    pkg: /' || warn "无 ~/pkg（放 SDK/librealsense 源码包）"

# ------------------------------------------------------------- 汇总
printf '\n================ 汇总 ================\n'
printf 'OK=%d  WARN=%d  MISS=%d\n' "${#OK[@]}" "${#WARN[@]}" "${#MISS[@]}"
if [ "${#MISS[@]}" -gt 0 ]; then printf '待办:\n'; printf '  - %s\n' "${MISS[@]}"; fi
if [ "${#WARN[@]}" -gt 0 ]; then printf '注意:\n'; printf '  - %s\n' "${WARN[@]}"; fi
exit 0
