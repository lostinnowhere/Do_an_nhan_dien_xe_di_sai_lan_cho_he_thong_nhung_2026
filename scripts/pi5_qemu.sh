#!/usr/bin/env bash
# Chạy máy ảo (VM) kiến trúc ARM64 mô phỏng Raspberry Pi 5 bằng QEMU — cấu hình tối giản.
#
# Pi 5 dùng SoC BCM2712 (4× Cortex-A76, GPU VideoCore VII). QEMU 11 chưa có
# kiểu máy (machine) "raspi5"/BCM2712 nên dùng machine virt + CPU cortex-a76 + 4 nhân +
# 4 GB RAM (đúng cấu hình Pi 5 4 GB). VM này chỉ chứng minh phần mềm chạy trên
# tập lệnh (ISA) ARM64 giống Pi 5; không mô phỏng GPIO/CSI/GPU.
#
# Cấu hình tối giản:
#   - Khởi động trực tiếp nhân hệ điều hành/initrd, không UEFI, không ảnh khởi tạo cloud-init.
#   - Đĩa gốc dạng raw, không qcow2; không 9p, không thiết bị đồ họa/âm thanh.
#   - Máy khách đã cắt cloud-init/snapd/python/grub/dịch vụ nền; journald ghi vào RAM.
#   - Không dùng bộ nhớ hoán đổi (swap), không luân chuyển nhật ký; console ghi ra tệp, không có getty.
#
# Dùng:
#   ./scripts/pi5_qemu.sh                 # 4 vCPU / 4 GB: đúng cấu hình Pi 5, dùng --threads 4
#   PERF=1 ./scripts/pi5_qemu.sh          # 8 vCPU / 8 GB: giả lập nhanh nhất, dùng --threads 8
#   MEM=8192 ./scripts/pi5_qemu.sh        # bản Pi 5 8 GB
#   TB_SIZE=2048 ./scripts/pi5_qemu.sh    # tb-cache lớn hơn (đo được không nhanh hơn)
#   CPU=max ./scripts/pi5_qemu.sh         # thử CPU khác; đo được CHẬM hơn cortex-a76
#   PIN_CPUS=0-15 ./scripts/pi5_qemu.sh   # ghim QEMU vào nhân hiệu năng (P-core) của máy chủ (đo được không nhanh hơn)
#   SSH: ssh -p 2222 -i /tmp/opencode/vm/id_ed25519 ubuntu@127.0.0.1
#   Thoát: Ctrl+A rồi X (nếu chạy foreground)
#
# Số đo YOLO11n INT8 640, 10 khung hình, máy chủ i7-12700 không tải:
#   4 vCPU / --threads 4: ~0,50 FPS (đúng cấu hình Pi 5)
#   8 vCPU / --threads 8: ~0,60-0,65 FPS (nhanh hơn ~1,3 lần)
#   10-12 vCPU: không nhanh hơn 8; ghim CPU và tb-size 2048 cũng không nhanh hơn.
#
# Cần VM đã dựng bằng ./scripts/setup_pi5_vm.sh:
#   $VM_DIR/vmlinuz, $VM_DIR/initrd.img, $VM_DIR/ubuntu-lean.raw

set -euo pipefail

VM_DIR="${VM_DIR:-/tmp/opencode/vm}"
PROFILE="${PROFILE:-pi5}"
PERF="${PERF:-0}"
if [ "$PERF" = "1" ] || [ "$PROFILE" = "perf" ]; then
  CPUS="${CPUS:-8}"
  MEM="${MEM:-8192}"
  TB_SIZE="${TB_SIZE:-1024}"
else
  CPUS="${CPUS:-4}"
  MEM="${MEM:-4096}"
  TB_SIZE="${TB_SIZE:-1024}"
fi
SSH_PORT="${SSH_PORT:-2222}"
CPU="${CPU:-cortex-a76}"
DISK="${DISK:-$VM_DIR/ubuntu-lean.raw}"
SERIAL_LOG="${SERIAL_LOG:-$VM_DIR/console.log}"
KERNEL="${KERNEL:-$VM_DIR/vmlinuz}"
INITRD="${INITRD:-$VM_DIR/initrd.img}"
ACCEL="${ACCEL:-tcg,thread=multi}"
if [ -n "$TB_SIZE" ]; then
  ACCEL="$ACCEL,tb-size=$TB_SIZE"
fi

for file in "$DISK" "$KERNEL" "$INITRD"; do
  if [ ! -f "$file" ]; then
    echo "Thiếu $file. Xem mục “Kiểm tra trên máy ảo ARM64” trong README.md." >&2
    exit 1
  fi
done

ARGS=(
  -machine virt
  -accel "$ACCEL"
  -cpu "$CPU"
  -smp "$CPUS"
  -m "$MEM"
  -nodefaults
  -display none
  -monitor none
  -serial "file:$SERIAL_LOG"
  -kernel "$KERNEL"
  -initrd "$INITRD"
  -append "root=/dev/vda1 ro rootwait rootflags=noatime noatime quiet loglevel=0 systemd.show_status=0 mitigations=off nowatchdog random.trust_cpu=on audit=0 fsck.mode=skip ipv6.disable=1 console=ttyAMA0"
  -drive "if=none,id=root,file=$DISK,format=raw,cache=writeback,aio=threads,discard=unmap"
  -device virtio-blk-pci,drive=root
  -netdev "user,id=n0,hostfwd=tcp::${SSH_PORT}-:22"
  -device virtio-net-pci,netdev=n0
  -no-reboot
)

if [ -n "${PIN_CPUS:-}" ]; then
  exec taskset -c "$PIN_CPUS" qemu-system-aarch64 "${ARGS[@]}"
else
  exec qemu-system-aarch64 "${ARGS[@]}"
fi
