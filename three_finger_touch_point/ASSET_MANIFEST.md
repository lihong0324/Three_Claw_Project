# Asset manifest

The default inference bundle uses the geometry-only prior-input checkpoint with
three retrieved neighbors. The files below are runtime assets, not source code.

These files are excluded from Git. Download all three files separately and place
them at the paths below before running inference. Neither `git clone` nor
`pip install -e .` downloads them.

Hugging Face: [`lihong0324/three-claw-contact-model`](https://huggingface.co/lihong0324/three-claw-contact-model)
(public, no sign-in needed; same paths as below, relative to `assets/`). From the
Three_Claw_Project root, `bash scripts/fetch_weights.sh` downloads all three
from Hugging Face, falls back to the GitLab package below, and checks SHA256.

Published package: **contact-model-assets / 1.0.0**, in the project's
[GitLab Package Registry](http://miislab-gitlab.synology.me:32769/itri/three_finger_grasp/-/packages).
All three uploaded files were downloaded again and their SHA256 hashes verified.
Sign in to the laboratory GitLab to browse/download private package files.
Download the files from the package page and place them at the paths below.

Direct API download endpoints (require authentication for private packages):

- [contact_prior_k3.pkl](http://miislab-gitlab.synology.me:32769/api/v4/projects/itri%2Fthree_finger_grasp/packages/generic/contact-model-assets/1.0.0/contact_prior_k3.pkl)
- [pointnet2_ssg_wo_normals.pth](http://miislab-gitlab.synology.me:32769/api/v4/projects/itri%2Fthree_finger_grasp/packages/generic/contact-model-assets/1.0.0/pointnet2_ssg_wo_normals.pth)
- [memory_bank_train.pt](http://miislab-gitlab.synology.me:32769/api/v4/projects/itri%2Fthree_finger_grasp/packages/generic/contact-model-assets/1.0.0/memory_bank_train.pt)

| Project path | Size | SHA256 |
|---|---:|---|
| `assets/checkpoints/contact_prior_k3.pkl` | 152,903,391 bytes | `39f425de94f82d0dc5b877fb0d32e42a8dca67107338ca116a49001eb1c58e63` |
| `assets/checkpoints/pointnet2_ssg_wo_normals.pth` | 17,790,172 bytes | `736a7136104fee7e92de99516bfd915c8b66b1c5432955dc37aa07f5808f6635` |
| `assets/memory_banks/memory_bank_train.pt` | 96,236,172 bytes | `f3ec3e96dd52af1f7129a884e0ef0d3c6fdd67e362d5aa7a6bf9a588cc9e6a23` |

Verify after transfer:

```bash
sha256sum assets/checkpoints/contact_prior_k3.pkl \
  assets/checkpoints/pointnet2_ssg_wo_normals.pth \
  assets/memory_banks/memory_bank_train.pt
```
