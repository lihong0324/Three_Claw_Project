# contactgen/networks/feature_extractor.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from .pointnet2 import PointNetSetAbstraction

class PointNet2GlobalEncoder(nn.Module):
    """
    標準 PointNet++ SSG (Single Scale Grouping) Classification Encoder
    架構參數對應: pointnet2_ssg_wo_normals
    """
    def __init__(self, in_dim=3, out_dim=1024):
        super().__init__()
        # in_dim=3 (XYZ only)
        
        # SA1: Input=[B, 3, N] -> Output=[B, 128, 512]
        # Params: npoint=512, radius=0.2, nsample=32, mlp=[64, 64, 128]
        self.sa1 = PointNetSetAbstraction(npoint=512, radius=0.2, nsample=32, in_channel=in_dim,
                                            mlp=[64, 64, 128], group_all=False)
        
        # SA2: Input=[B, 128+3, 512] -> Output=[B, 256, 128]
        # Params: npoint=128, radius=0.4, nsample=64, mlp=[128, 128, 256]
        self.sa2 = PointNetSetAbstraction(npoint=128, radius=0.4, nsample=64, in_channel=128 + 3,
                                            mlp=[128, 128, 256], group_all=False)
        
        # SA3: Input=[B, 256+3, 128] -> Output=[B, 1024, 1]
        # Params: Global, mlp=[256, 512, 1024]
        self.sa3 = PointNetSetAbstraction(npoint=None, radius=None, nsample=None, in_channel=256 + 3,
                                            mlp=[256, 512, 1024], group_all=True)

    def forward(self, xyz):
        """
        Input:
            xyz: [B, N, 3] (XYZ only)
        Output:
            global_feat: [B, out_dim]
        """
        # PointNet++ Utils 預期輸入格式為 [B, C, N]
        xyz = xyz.permute(0, 2, 1) # [B, 3, N]
        
        # 對於 wo_normals 模型，feature (points) 一開始是 None
        l0_xyz = xyz
        l0_points = None

        # Layer 1
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        
        # Layer 2
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        
        # Layer 3 (Global)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points) 
        
        # Flatten -> [B, 1024]
        global_feat = l3_points.view(l3_points.size(0), -1) 
        
        return global_feat


class MultiModalFeatureExtractor(nn.Module):
    """
    整合 CLIP 和 PointNet++ 的特徵提取器
    """
    def __init__(self, device, pointnet_in_dim=3,
                 pointnet_weights_path=None, use_clip_text=False):
        super().__init__()
        self.device = device
        
        # The default migrated checkpoint uses geometry-only retrieval. CLIP is
        # imported lazily only for a text-conditioned checkpoint.
        self.clip_model = None
        self.preprocess = None
        self._clip = None
        if use_clip_text:
            import clip
            self._clip = clip
            self.clip_model, self.preprocess = clip.load("ViT-B/32", device=device)
            self.clip_model.eval()
            for param in self.clip_model.parameters():
                param.requires_grad = False
            
        # 2. 載入 PointNet++ 模型
        # 強制使用 in_dim=3，因為我們的權重檔是 wo_normals
        print("Loading PointNet++ model (SSG, wo_normals)...")
        self.pointnet = PointNet2GlobalEncoder(in_dim=3, out_dim=1024).to(device)
        
        if pointnet_weights_path:
            print(f"Loading PointNet weights from {pointnet_weights_path}")
            
            # --- Robust Loading Logic ---
            try:
                checkpoint = torch.load(pointnet_weights_path, map_location=device, weights_only=False)
                
                # 自動拆包
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif isinstance(checkpoint, dict) and 'network' in checkpoint:
                    state_dict = checkpoint['network']
                else:
                    state_dict = checkpoint
                
                # 過濾並載入
                model_dict = self.pointnet.state_dict()
                pretrained_dict = {}
                for k, v in state_dict.items():
                    # 處理可能的 module. 前綴
                    if k.startswith('module.'): k = k[7:]
                    
                    if k in model_dict:
                        if v.shape == model_dict[k].shape:
                            pretrained_dict[k] = v
                        else:
                            print(f"  [Skip] Shape mismatch: {k} (File: {v.shape} vs Model: {model_dict[k].shape})")
                
                print(f"  > Successfully loaded {len(pretrained_dict)} / {len(model_dict)} layers.")
                model_dict.update(pretrained_dict)
                self.pointnet.load_state_dict(model_dict)
                
            except Exception as e:
                print(f"Error loading weights: {e}")
                print("Proceeding with random weights (NOT RECOMMENDED for Retrieval)")
        else:
            print("Warning: PointNet++ initialized with random weights!")

        self.pointnet.eval()

    def extract_text_feature(self, text_list):
        if self.clip_model is None:
            return torch.zeros(len(text_list), 512, device=self.device)
        text_tokens = self._clip.tokenize(text_list).to(self.device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        return text_features.float()

    @torch.no_grad()
    def extract_object_feature(self, obj_xyz):
        """
        輸入: point cloud tensor [B, N, 3] (注意：只要 XYZ)
        輸出: normalized features [B, 1024]
        """
        # 確保只取前 3 個 channel (XYZ)
        if obj_xyz.shape[-1] > 3:
            obj_xyz = obj_xyz[:, :, :3]

        obj_features = self.pointnet(obj_xyz)
        obj_features = obj_features / obj_features.norm(dim=1, keepdim=True)
        return obj_features
