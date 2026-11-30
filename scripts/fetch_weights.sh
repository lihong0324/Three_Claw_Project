#!/usr/bin/env bash
# ============================================================
# 從實驗室 GitLab 的 Package Registry 下載 N5K3 接觸點權重（contact-model-assets 1.0.0），核對 SHA256 後放到
# three_finger_touch_point/assets/。檔案和 SHA256 跟 three_finger_touch_point/ASSET_MANIFEST.md 相同。
#
# 用法（專案根目錄）：
#   read -rsp 'GitLab token: ' GITLAB_TOKEN; echo; export GITLAB_TOKEN   # 不顯示、不留在指令歷史
#   bash scripts/fetch_weights.sh
#
# token 至少要有 read_api 權限，帳號在 itri/three_finger_grasp 至少要是 Reporter。
# 已經存在、而且 SHA256 正確的檔案會跳過，可以重複執行。
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

GITLAB_URL=${GITLAB_URL:-http://miislab-gitlab.synology.me:32769}
PACKAGE="$GITLAB_URL/api/v4/projects/itri%2Fthree_finger_grasp/packages/generic/contact-model-assets/1.0.0"
DEST=three_finger_touch_point/assets

# 檔名  放在 assets/ 底下的位置  SHA256
FILES=(
  "contact_prior_k3.pkl         checkpoints/contact_prior_k3.pkl         39f425de94f82d0dc5b877fb0d32e42a8dca67107338ca116a49001eb1c58e63"
  "pointnet2_ssg_wo_normals.pth checkpoints/pointnet2_ssg_wo_normals.pth 736a7136104fee7e92de99516bfd915c8b66b1c5432955dc37aa07f5808f6635"
  "memory_bank_train.pt         memory_banks/memory_bank_train.pt        f3ec3e96dd52af1f7129a884e0ef0d3c6fdd67e362d5aa7a6bf9a588cc9e6a23"
)

hash_ok() { [[ -f "$1" ]] && [[ "$(sha256sum "$1" | cut -d' ' -f1)" == "$2" ]]; }

need_download=0
for entry in "${FILES[@]}"; do
  read -r name path sha <<< "$entry"
  hash_ok "$DEST/$path" "$sha" || need_download=1
done
if (( need_download == 0 )); then
  echo "三個權重都已經在 $DEST/，SHA256 正確，不用下載。"
  exit 0
fi

if [[ -z "${GITLAB_TOKEN:-}" ]]; then
  echo "需要 GITLAB_TOKEN：在 GitLab 的 User Settings -> Access Tokens 建一個有 read_api 權限的 token，再執行"
  echo "  read -rsp 'GitLab token: ' GITLAB_TOKEN; echo; export GITLAB_TOKEN"
  echo "  bash scripts/fetch_weights.sh"
  exit 1
fi

for entry in "${FILES[@]}"; do
  read -r name path sha <<< "$entry"
  out="$DEST/$path"
  if hash_ok "$out" "$sha"; then
    echo "跳過 $out（已存在，SHA256 正確）"
    continue
  fi
  mkdir -p "$(dirname "$out")"
  echo "下載 $name -> $out"
  # token 從檔案描述子傳給 curl，不會出現在指令列（ps 看不到）
  code=$(curl --silent --show-error --location --output "$out.part" --write-out '%{http_code}' \
              --header @<(printf 'PRIVATE-TOKEN: %s\n' "$GITLAB_TOKEN") "$PACKAGE/$name") || code=000
  if [[ "$code" != 200 ]]; then
    rm -f "$out.part"
    case "$code" in
      401) echo "失敗（401）：token 不對或過期。" ;;
      403|404) echo "失敗（$code）：沒有 itri/three_finger_grasp 的權限（至少要 Reporter），或 token 缺 read_api。" ;;
      000) echo "失敗：連不到 $GITLAB_URL（要在實驗室網路或 VPN 裡）。" ;;
      *) echo "失敗（HTTP $code）。" ;;
    esac
    exit 1
  fi
  if ! hash_ok "$out.part" "$sha"; then
    rm -f "$out.part"
    echo "失敗：$name 的 SHA256 不對，檔案可能沒下載完整，請重跑。"
    exit 1
  fi
  mv "$out.part" "$out"
done
echo "完成：三個權重都在 $DEST/，SHA256 已核對。"
