#!/usr/bin/env bash
# Tối giản máy khách (guest) Ubuntu 24.04 ARM64 cho mô phỏng Pi 5.
# Chạy TRONG guest (root), sau khi cloud-init đã xong. Không xoá cơ sở dữ liệu dpkg.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "=== trim: bắt đầu ==="

# 1. Tắt các dịch vụ (service) và bộ hẹn giờ (timer) không cần cho máy ảo chạy giao diện dòng lệnh (CLI) và SSH.
for unit in \
  ModemManager.service multipathd.service multipathd.socket \
  unattended-upgrades.service udisks2.service rsyslog.service cron.service \
  sysstat.service sysstat-collect.timer sysstat-summary.timer \
  fwupd-refresh.timer update-notifier-download.timer update-notifier-motd.timer \
  motd-news.timer apt-daily.timer apt-daily-upgrade.timer \
  e2scrub_all.timer e2scrub_reap.service fstrim.timer logrotate.timer \
  man-db.timer dpkg-db-backup.timer systemd-tmpfiles-clean.timer \
  getty@tty1.service serial-getty@ttyAMA0.service \
  apparmor.service plymouth-start.service plymouth-read-write.service \
  plymouth-quit.service plymouth-quit-wait.service \
  systemd-update-utmp.service systemd-update-utmp-runlevel.service \
  systemd-timesyncd.service blk-availability.service lvm2-monitor.service \
  open-iscsi.service iscsid.socket ufw.service packagekit.service polkit.service; do
  systemctl disable --now "$unit" 2>/dev/null || true
done
# Vô hiệu hóa hẳn giao diện console getty và trình phân giải tên tĩnh: chỉ cần SSH và networkd.
systemctl mask --now serial-getty@ttyAMA0.service getty@tty1.service \
  systemd-resolved.service 2>/dev/null || true

# 2. Gỡ các gói không dùng (chỉ gỡ gói thực sự đã cài).
WANT=(
  cloud-init snapd fwupd update-notifier update-notifier-common motd-news-config
  apport apport-symptoms whoopsie pollinate multipath-tools modemmanager
  unattended-upgrades udisks2 rsyslog cron sysstat man-db manpages
  git vim vim-runtime vim-tiny nano ufw open-iscsi lvm2 networkd-dispatcher
  ubuntu-advantage-tools ubuntu-pro-client
  linux-headers-6.8.0-155 linux-headers-6.8.0-155-generic linux-tools-6.8.0-155
  plymouth plymouth-theme-ubuntu-text ssh-import-id command-not-found
)
INSTALLED=()
for pkg in "${WANT[@]}"; do
  if dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q "install ok installed"; then
    INSTALLED+=("$pkg")
  fi
done
if [ "${#INSTALLED[@]}" -gt 0 ]; then
  apt-get purge -y "${INSTALLED[@]}" || true
fi
apt-get autoremove --purge -y || true

# 4. Mạng bằng systemd-networkd trực tiếp (bỏ netplan).
mkdir -p /etc/systemd/network
cat > /etc/systemd/network/10-eth.network <<'EOF'
[Match]
Name=en*

[Network]
DHCP=ipv4
EOF
rm -rf /etc/netplan /etc/cloud

# 5. SSH: xác thực bằng khóa, giữ PAM (bỏ PAM làm SSH từ chối publickey trên ảnh này).
if [ -f /etc/ssh/sshd_config ]; then
  sed -i 's/^#\?UsePAM.*/UsePAM yes/' /etc/ssh/sshd_config
  grep -q '^UseDNS' /etc/ssh/sshd_config || echo 'UseDNS no' >> /etc/ssh/sshd_config
  rm -f /etc/ssh/sshd_config.d/50-cloud-init.conf /etc/ssh/sshd_config.d/60-cloudimg-settings.conf
fi
systemctl enable ssh.socket 2>/dev/null || true

# 6. Journald ghi RAM, không ghi đĩa.
mkdir -p /etc/systemd/journald.conf.d
cat > /etc/systemd/journald.conf.d/99-lean.conf <<'EOF'
[Journal]
Storage=none
ForwardToSyslog=no
RuntimeMaxUse=2M
SystemMaxUse=2M
EOF
rm -rf /var/log/journal

# 7. noatime cho root/boot.
sed -i 's/^\(LABEL=cloudimg-rootfs[[:space:]]\+\/[[:space:]]\+ext4[[:space:]]\+\)[^[:space:]]*/\1noatime,discard,commit=30,errors=remount-ro/' /etc/fstab
sed -i 's/^\(LABEL=BOOT[[:space:]]\+\/boot[[:space:]]\+ext4[[:space:]]\+\)[^[:space:]]*/\1noatime,defaults/' /etc/fstab

# 8. Dọn cuối: tài liệu, ngôn ngữ, bộ nhớ đệm, nhật ký (sau khi đã gỡ gói xong).
apt-get clean
rm -rf /var/lib/apt/lists/* /var/cache/apt/* /var/cache/* \
       /usr/share/doc/* /usr/share/man/* /usr/share/info/* \
       /usr/share/locale/* /usr/share/help/* /var/log/* /tmp/* 2>/dev/null || true
mkdir -p /usr/share/locale/C.utf8

echo "=== trim: xong ==="
df -h /
systemctl list-units --type=service --state=running --no-legend | awk '{print $1}'
touch /trim.done
