#!/usr/bin/env bash
# Mount the shared EFS and point runs/, results/ and logs/ at it, so several GPU instances can run
# scripts/phase2.sh together (runs are claimed atomically there). Run on each instance:
#   bash scripts/mount_shared.sh fs-XXXX --migrate   # the first instance: copies its runs/results/logs over
#   bash scripts/mount_shared.sh fs-XXXX             # every other instance: local copies are set aside
set -euo pipefail
cd "$(dirname "$0")/.."
FS=${1:?usage: mount_shared.sh EFS_ID [--migrate]}
MNT=/mnt/efs
DNS=$FS.efs.us-west-2.amazonaws.com
dpkg -s nfs-common >/dev/null 2>&1 || {
  sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nfs-common >/dev/null
}
sudo mkdir -p $MNT
grep -q "$DNS" /etc/fstab || echo "$DNS:/ $MNT nfs4 nfsvers=4.1,rsize=1048576,wsize=1048576,hard,timeo=600,retrans=2,noresvport,_netdev,nofail 0 0" \
  | sudo tee -a /etc/fstab >/dev/null
mountpoint -q $MNT || sudo mount $MNT
sudo mkdir -p $MNT/cs230
sudo chown ubuntu:ubuntu $MNT/cs230
for d in runs results logs; do
  [ -L "$d" ] && continue
  mkdir -p "$d" "$MNT/cs230/$d"
  [ "${2:-}" = --migrate ] && rsync -a "$d/" "$MNT/cs230/$d/"
  mv "$d" "${d}_local"
  ln -s "$MNT/cs230/$d" "$d"
done
ls -la runs results logs | head -5
