#!/usr/bin/env bash
# Dựng máy ảo (VM) Ubuntu 24.04 ARM64 tối giản để mô phỏng Raspberry Pi 5 bằng QEMU.
#
# Kết quả trong $VM_DIR:
#   vmlinuz, initrd.img   nhân hệ điều hành/initrd để khởi động trực tiếp (không UEFI)
#   ubuntu-lean.raw      đĩa root raw sparse
#   id_ed25519           SSH key
# sau đó chạy: ./scripts/pi5_qemu.sh
#
# Cần: qemu-system-aarch64, qemu-img, xorriso, ssh/scp, curl.
# Tùy chọn: đặt sẵn tệp share/laneguard-arm64-runtime.tgz để cài lõi C++ vào
# /opt/laneguard trong VM.
#
# Dùng:
#   ./scripts/setup_pi5_vm.sh                 # dựng mới trong /tmp/opencode/vm
#   VM_DIR=/path ./scripts/setup_pi5_vm.sh    # dựng ở thư mục khác
#   FORCE=1 ./scripts/setup_pi5_vm.sh         # dựng lại từ đầu

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VM_DIR="${VM_DIR:-/tmp/opencode/vm}"
SSH_PORT="${SSH_PORT:-2222}"
BUILD_CPUS="${BUILD_CPUS:-4}"
BUILD_MEM="${BUILD_MEM:-4096}"
IMAGE_URL="https://cloud-images.ubuntu.com/releases/24.04/release/ubuntu-24.04-server-cloudimg-arm64.img"
SSH_OPTS=(-p "$SSH_PORT" -i "$VM_DIR/id_ed25519" -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null -o ConnectTimeout=5 -o LogLevel=ERROR)

mkdir -p "$VM_DIR"

if [ -f "$VM_DIR/ubuntu-lean.raw" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "Đã có $VM_DIR/ubuntu-lean.raw (dùng FORCE=1 để dựng lại)." >&2
  exit 0
fi

for tool in qemu-system-aarch64 qemu-img xorriso ssh scp curl; do
  command -v "$tool" >/dev/null || { echo "Thiếu $tool" >&2; exit 1; }
done

echo "== 1/6 Tải ảnh đám mây (cloud image) nếu chưa có"
if [ ! -f "$VM_DIR/ubuntu-24.04-arm64.img" ]; then
  curl -L --fail --retry 3 -o "$VM_DIR/ubuntu-24.04-arm64.img" "$IMAGE_URL"
fi
cp -f "$VM_DIR/ubuntu-24.04-arm64.img" "$VM_DIR/ubuntu.img"
cp -f /usr/share/AAVMF/AAVMF_VARS.fd "$VM_DIR/AAVMF_VARS.fd"

echo "== 2/6 Tạo SSH key và seed cloud-init"
if [ ! -f "$VM_DIR/id_ed25519" ]; then
  ssh-keygen -t ed25519 -N '' -f "$VM_DIR/id_ed25519" -C laneguard >/dev/null
fi
cat > "$VM_DIR/user-data" <<CFG
#cloud-config
users:
  - name: ubuntu
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys:
      - $(cat "$VM_DIR/id_ed25519.pub")
ssh_pwauth: false
package_update: false
CFG
printf 'instance-id: laneguard-vm-1\nlocal-hostname: laneguard\n' > "$VM_DIR/meta-data"
xorriso -as mkisofs -output "$VM_DIR/seed.iso" -volid CIDATA -joliet -rock \
  "$VM_DIR/user-data" "$VM_DIR/meta-data" >/dev/null 2>&1

echo "== 3/6 Khởi động máy ảo lần đầu (cloud-init, UEFI)"
rm -f "$VM_DIR/firstboot.log"
qemu-system-aarch64 \
  -machine virt -accel "tcg,thread=multi,tb-size=1024" -cpu cortex-a76 \
  -smp "$BUILD_CPUS" -m "$BUILD_MEM" -display none -monitor none \
  -serial "file:$VM_DIR/firstboot.log" \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/AAVMF/AAVMF_CODE.fd \
  -drive if=pflash,format=raw,file="$VM_DIR/AAVMF_VARS.fd" \
  -drive if=virtio,format=qcow2,file="$VM_DIR/ubuntu.img" \
  -drive if=virtio,format=raw,file="$VM_DIR/seed.iso" \
  -netdev "user,id=n0,hostfwd=tcp::${SSH_PORT}-:22" \
  -device virtio-net-pci,netdev=n0 &
QEMU_PID=$!
trap 'kill $QEMU_PID 2>/dev/null || true' EXIT

echo "   chờ SSH (tối đa 5 phút)…"
for _ in $(seq 1 300); do
  if ssh "${SSH_OPTS[@]}" -o BatchMode=yes ubuntu@127.0.0.1 true 2>/dev/null; then
    break
  fi
  sleep 1
done
ssh "${SSH_OPTS[@]}" -o BatchMode=yes ubuntu@127.0.0.1 true

echo "== 4/6 Chạy trim trong guest"
scp -P "$SSH_PORT" -i "$VM_DIR/id_ed25519" -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null "$ROOT/scripts/vm/trim_guest.sh" ubuntu@127.0.0.1:/tmp/trim_guest.sh
ssh "${SSH_OPTS[@]}" ubuntu@127.0.0.1 \
  'sudo systemd-run --unit=trim --collect --property=StandardOutput=append:/trim.log --property=StandardError=append:/trim.log /bin/bash /tmp/trim_guest.sh'
for _ in $(seq 1 600); do
  if ssh "${SSH_OPTS[@]}" ubuntu@127.0.0.1 'test -f /trim.done' 2>/dev/null; then
    break
  fi
  sleep 1
done
ssh "${SSH_OPTS[@]}" ubuntu@127.0.0.1 'test -f /trim.done && tail -12 /trim.log'

echo "== 5/6 Tắt máy ảo, khởi động lại để lấy nhân/initrd và cài môi trường chạy (nếu có)"
ssh "${SSH_OPTS[@]}" ubuntu@127.0.0.1 'sudo poweroff' || true
wait $QEMU_PID || true
trap - EXIT

qemu-system-aarch64 \
  -machine virt -accel "tcg,thread=multi,tb-size=1024" -cpu cortex-a76 \
  -smp "$BUILD_CPUS" -m "$BUILD_MEM" -display none -monitor none \
  -serial "file:$VM_DIR/secondboot.log" \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/AAVMF/AAVMF_CODE.fd \
  -drive if=pflash,format=raw,file="$VM_DIR/AAVMF_VARS.fd" \
  -drive if=virtio,format=qcow2,file="$VM_DIR/ubuntu.img" \
  -netdev "user,id=n0,hostfwd=tcp::${SSH_PORT}-:22" \
  -device virtio-net-pci,netdev=n0 &
QEMU_PID=$!
trap 'kill $QEMU_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 300); do
  if ssh "${SSH_OPTS[@]}" -o BatchMode=yes ubuntu@127.0.0.1 true 2>/dev/null; then
    break
  fi
  sleep 1
done
ssh "${SSH_OPTS[@]}" -o BatchMode=yes ubuntu@127.0.0.1 true

ssh "${SSH_OPTS[@]}" ubuntu@127.0.0.1 'sudo cat /boot/vmlinuz-* > /tmp/vmlinuz; sudo cat /boot/initrd.img-* > /tmp/initrd.img'
scp -P "$SSH_PORT" -i "$VM_DIR/id_ed25519" -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null ubuntu@127.0.0.1:/tmp/vmlinuz "$VM_DIR/vmlinuz"
scp -P "$SSH_PORT" -i "$VM_DIR/id_ed25519" -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null ubuntu@127.0.0.1:/tmp/initrd.img "$VM_DIR/initrd.img"

RUNTIME_TGZ="$VM_DIR/share/laneguard-arm64-runtime.tgz"
if [ -f "$RUNTIME_TGZ" ]; then
  echo "   cài runtime C++ vào /opt/laneguard"
  scp -P "$SSH_PORT" -i "$VM_DIR/id_ed25519" -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null "$RUNTIME_TGZ" ubuntu@127.0.0.1:/tmp/runtime.tgz
  ssh "${SSH_OPTS[@]}" ubuntu@127.0.0.1 \
    'sudo mkdir -p /opt/laneguard && sudo tar xzf /tmp/runtime.tgz -C /opt/laneguard && rm -f /tmp/runtime.tgz'
fi

ssh "${SSH_OPTS[@]}" ubuntu@127.0.0.1 'sudo poweroff' || true
wait $QEMU_PID || true
trap - EXIT

echo "== 6/6 Chuyển raw sparse"
qemu-img convert -O raw -S 4k "$VM_DIR/ubuntu.img" "$VM_DIR/ubuntu-lean.raw"

cat <<DONE

Xong. Boot Pi 5 simulation:
  ./scripts/pi5_qemu.sh            # 4 vCPU / 4 GB
  PERF=1 ./scripts/pi5_qemu.sh     # 8 vCPU / 8 GB
SSH:
  ssh -p $SSH_PORT -i $VM_DIR/id_ed25519 ubuntu@127.0.0.1
DONE
