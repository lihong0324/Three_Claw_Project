#!/usr/bin/env bash
# ============================================================
# 下載 N5K3 接觸點的三個權重，核對 SHA256 後放到 three_finger_touch_point/assets/。
# 檔案和 SHA256 跟 three_finger_touch_point/ASSET_MANIFEST.md 相同。
#
# 先從 Hugging Face（lihong0324/three-claw-contact-model）下載；下載不到、而且有設 GITLAB_TOKEN 的話，
# 改從實驗室 GitLab 的 Package Registry（contact-model-assets 1.0.0）下載。
#
# 用法（專案根目錄）：
#   bash scripts/fetch_weights.sh
#
# Hugging Face 的 repo 是公開的，不用登入。有 `hf auth login` 的 token 或 HF_TOKEN 的話會一起帶上。
# 改用實驗室 GitLab 的話（要在實驗室網路或 VPN 裡）：
#   read -rsp 'GitLab token: ' GITLAB_TOKEN; echo; export GITLAB_TOKEN   # 不顯示、不留在指令歷史
#   bash scripts/fetch_weights.sh
# GitLab token 至少要有 read_api 權限，帳號在 itri/three_finger_grasp 至少要是 Reporter。
#
# 已經存在、而且 SHA256 正確的檔案會跳過，可以重複執行。
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

HF_REPO=${HF_REPO:-lihong0324/three-claw-contact-model}
HF_BASE="https://huggingface.co/$HF_REPO/resolve/main"
GITLAB_URL=${GITLAB_URL:-http://miislab-gitlab.synology.me:32769}
GITLAB_BASE="$GITLAB_URL/api/v4/projects/itri%2Fthree_finger_grasp/packages/generic/contact-model-assets/1.0.0"
DEST=three_finger_touch_point/assets

# 檔名  放在 assets/ 底下的位置（也是在 Hugging Face repo 裡的位置）  SHA256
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

# Hugging Face token：HF_TOKEN，或 `hf auth login` 存的檔案。repo 公開的話不需要。
HF_TOKEN=${HF_TOKEN:-}
hf_token_file="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
if [[ -z "$HF_TOKEN" && -r "$hf_token_file" ]]; then
  HF_TOKEN=$(<"$hf_token_file")
fi

# fetch <網址> <輸出檔> <header 或空字串>：印出 HTTP 狀態碼（連不上是 000）。
# header 從檔案描述子傳給 curl，token 不會出現在指令列（ps 看不到）。
# Hugging Face 會轉址到 CDN，curl 轉址到別的網站時不會帶上這個 header。
fetch() {
  local url=$1 out=$2 header=$3
  local args=(--silent --location --output "$out" --write-out '%{http_code}')
  if [[ -n "$header" ]]; then
    curl "${args[@]}" --header @<(printf '%s\n' "$header") "$url" 2>/dev/null || true
  else
    curl "${args[@]}" "$url" 2>/dev/null || true
  fi
}

explain_hf() {
  case "$1" in
    401|403|404)
      if [[ -n "$HF_TOKEN" ]]; then
        echo "  Hugging Face（$1）：token 無效或過期，或你的帳號沒有 $HF_REPO 的權限。"
      else
        echo "  Hugging Face（$1）：找不到 $HF_REPO，或它改成不公開了（不公開時要先 \`hf auth login\` 或設 HF_TOKEN）。"
      fi ;;
    000) echo "  Hugging Face：連不到 huggingface.co。" ;;
    hash) echo "  Hugging Face：下載的檔案 SHA256 不對，可能沒下載完整。" ;;
    *) echo "  Hugging Face：HTTP $1。" ;;
  esac
}

explain_gitlab() {
  case "$1" in
    skip) echo "  實驗室 GitLab：沒有設 GITLAB_TOKEN，沒有試。" ;;
    401) echo "  實驗室 GitLab（401）：token 不對或過期。" ;;
    403|404) echo "  實驗室 GitLab（$1）：沒有 itri/three_finger_grasp 的權限（至少要 Reporter），或 token 缺 read_api。" ;;
    000) echo "  實驗室 GitLab：連不到 $GITLAB_URL（要在實驗室網路或 VPN 裡）。" ;;
    hash) echo "  實驗室 GitLab：下載的檔案 SHA256 不對，可能沒下載完整。" ;;
    *) echo "  實驗室 GitLab：HTTP $1。" ;;
  esac
}

hf_header=""
[[ -n "$HF_TOKEN" ]] && hf_header="Authorization: Bearer $HF_TOKEN"
gitlab_header=""
[[ -n "${GITLAB_TOKEN:-}" ]] && gitlab_header="PRIVATE-TOKEN: $GITLAB_TOKEN"

for entry in "${FILES[@]}"; do
  read -r name path sha <<< "$entry"
  out="$DEST/$path"
  if hash_ok "$out" "$sha"; then
    echo "跳過 $out（已存在，SHA256 正確）"
    continue
  fi
  mkdir -p "$(dirname "$out")"

  echo "下載 $name（Hugging Face）-> $out"
  hf_status=$(fetch "$HF_BASE/$path" "$out.part" "$hf_header")
  if [[ "$hf_status" == 200 ]] && ! hash_ok "$out.part" "$sha"; then hf_status=hash; fi
  if [[ "$hf_status" == 200 ]]; then
    mv "$out.part" "$out"
    continue
  fi
  rm -f "$out.part"

  gl_status=skip
  if [[ -n "$gitlab_header" ]]; then
    echo "下載 $name（實驗室 GitLab）-> $out"
    gl_status=$(fetch "$GITLAB_BASE/$name" "$out.part" "$gitlab_header")
    if [[ "$gl_status" == 200 ]] && ! hash_ok "$out.part" "$sha"; then gl_status=hash; fi
    if [[ "$gl_status" == 200 ]]; then
      mv "$out.part" "$out"
      continue
    fi
    rm -f "$out.part"
  fi

  echo "失敗：$name 下載不到。"
  explain_hf "$hf_status"
  explain_gitlab "$gl_status"
  echo "檔案清單和其他取得方式見 three_finger_touch_point/ASSET_MANIFEST.md。"
  exit 1
done
echo "完成：三個權重都在 $DEST/，SHA256 已核對。"
