import numpy as np
import torch
import trimesh
from pytorch3d.renderer import (
    AmbientLights,
    BlendParams,
    MeshRasterizer,
    MeshRenderer,
    PointLights,
    RasterizationSettings,
    SoftPhongShader,
    TexturesUV,
    TexturesVertex,
)
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection


class PyTorch3DMeshRenderer:
    """Fast GPU mesh renderer using PyTorch3D with exact OpenCV camera projection."""

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self._mesh_cache = {}

    def prepare_mesh(self, key, mesh: trimesh.Trimesh) -> Meshes:
        if key in self._mesh_cache:
            return self._mesh_cache[key]

        verts = torch.as_tensor(np.asarray(mesh.vertices, dtype=np.float32), device=self.device)
        faces = torch.as_tensor(np.asarray(mesh.faces, dtype=np.int64), device=self.device)

        textures = None
        if hasattr(mesh, "visual") and mesh.visual is not None:
            kind = getattr(mesh.visual, "kind", None)
            if kind == "texture" and getattr(mesh.visual, "uv", None) is not None:
                mat = getattr(mesh.visual, "material", None)
                img = getattr(mat, "image", None) if mat is not None else None
                if img is not None:
                    img_rgb = img.convert("RGB")
                    if max(img_rgb.size) > 512:
                        img_rgb = img_rgb.resize((512, 512))
                    tex_np = np.asarray(img_rgb, dtype=np.float32) / 255.0
                    tex_t = torch.as_tensor(tex_np, device=self.device)[None]  # (1, H, W, 3)
                    uv_np = np.asarray(mesh.visual.uv, dtype=np.float32)
                    uv_t = torch.as_tensor(uv_np, device=self.device)[None]
                    textures = TexturesUV(maps=tex_t, faces_uvs=faces[None], verts_uvs=uv_t)
            if textures is None and hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
                vc = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)
                if vc.ndim == 2 and vc.shape[0] == len(verts):
                    vc_rgb = vc[:, :3] / 255.0
                    textures = TexturesVertex(verts_features=torch.as_tensor(vc_rgb, device=self.device)[None])

        if textures is None:
            vc = torch.full((1, len(verts), 3), 0.7, dtype=torch.float32, device=self.device)
            textures = TexturesVertex(verts_features=vc)

        p3d_mesh = Meshes(verts=[verts], faces=[faces], textures=textures)
        self._mesh_cache[key] = p3d_mesh
        return p3d_mesh

    @torch.no_grad()
    def render_batch(
        self,
        p3d_mesh: Meshes,
        poses: torch.Tensor,
        Ks: torch.Tensor,
        out_size: tuple,
        return_normals: bool = False,
    ):
        """
        Render a single mesh at a batch of OpenCV poses into cropped/full cameras.
        @poses: (B, 4, 4) float32 tensor in meters (object-to-camera)
        @Ks: (B, 3, 3) float32 tensor (effective intrinsics, e.g. tf_to_crop @ K)
        @out_size: (H_out, W_out)
        Returns dict with:
          rgb: (B, 3, H, W) in [0, 255]
          depth: (B, 1, H, W) in meters (0 for background)
          xyz_map: (B, 3, H, W) in camera frame (meters)
          mask: (B, 1, H, W) bool
          normal_map (optional): (B, 3, H, W) unit normals in camera frame
        """
        B = poses.shape[0]
        H_out, W_out = int(out_size[0]), int(out_size[1])
        R = poses[:, :3, :3].float().to(self.device)
        tvec = poses[:, :3, 3].float().to(self.device)
        Ks = Ks.float().to(self.device)
        image_size = torch.tensor([[H_out, W_out]], dtype=torch.float32, device=self.device).expand(B, 2)

        cameras = cameras_from_opencv_projection(R=R, tvec=tvec, camera_matrix=Ks, image_size=image_size)
        raster_settings = RasterizationSettings(
            image_size=(H_out, W_out),
            blur_radius=0.0,
            faces_per_pixel=1,
            bin_size=0,
        )
        rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
        lights = AmbientLights(device=self.device, ambient_color=((0.85, 0.85, 0.85),))
        # Add subtle frontal light for shading cues while keeping colors accurate
        lights = PointLights(
            device=self.device,
            ambient_color=((0.65, 0.65, 0.65),),
            diffuse_color=((0.35, 0.35, 0.35),),
            specular_color=((0.05, 0.05, 0.05),),
            location=((0.0, 0.0, 0.0),),
        )
        blend_params = BlendParams(background_color=(0.0, 0.0, 0.0))
        shader = SoftPhongShader(device=self.device, cameras=cameras, lights=lights, blend_params=blend_params)

        meshes_b = p3d_mesh.extend(B)
        fragments = rasterizer(meshes_b)
        images = shader(fragments, meshes_b)  # (B, H, W, 4) in [0, 1]

        pix_to_face = fragments.pix_to_face[..., 0]  # (B, H, W)
        mask = pix_to_face >= 0
        zbuf = fragments.zbuf[..., 0]
        depth = torch.where(mask, zbuf, torch.zeros_like(zbuf))

        rgb = (images[..., :3].clamp(0.0, 1.0) * 255.0) * mask[..., None].float()
        rgb = rgb.permute(0, 3, 1, 2).contiguous()  # (B, 3, H, W)

        # Unproject (u, v, depth) with K_eff^-1 -> exact camera-frame 3D XYZ
        vs, us = torch.meshgrid(
            torch.arange(H_out, device=self.device, dtype=torch.float32),
            torch.arange(W_out, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        ones = torch.ones_like(us)
        pix_h = torch.stack([us, vs, ones], dim=-1).reshape(1, H_out * W_out, 3).expand(B, -1, -1)
        K_inv = torch.linalg.inv(Ks)  # (B, 3, 3)
        rays = torch.bmm(pix_h, K_inv.transpose(1, 2)).reshape(B, H_out, W_out, 3)
        xyz_map = rays * depth[..., None]
        xyz_map = (xyz_map * mask[..., None].float()).permute(0, 3, 1, 2).contiguous()

        out = {
            "rgb": rgb,
            "depth": depth[:, None].contiguous(),
            "xyz_map": xyz_map,
            "mask": mask[:, None].contiguous(),
        }

        if return_normals:
            # Interpolate face vertex normals in object frame, then rotate by R into camera frame
            v_norms = p3d_mesh.verts_normals_packed()  # (V, 3)
            faces_packed = p3d_mesh.faces_packed()     # (F, 3)
            F_single = faces_packed.shape[0]
            face_v_norms = v_norms[faces_packed]       # (F, 3, 3)
            local_face = torch.clamp(pix_to_face % F_single, min=0)
            bary = fragments.bary_coords[..., 0, :]    # (B, H, W, 3)
            fn = face_v_norms[local_face]              # (B, H, W, 3, 3)
            n_obj = (fn * bary[..., None]).sum(dim=-2) # (B, H, W, 3)
            n_cam = torch.einsum("bij,bhwj->bhwi", R, n_obj)
            n_cam = n_cam / (torch.linalg.norm(n_cam, dim=-1, keepdim=True).clamp(min=1e-8))
            n_cam = n_cam * mask[..., None].float()
            out["normal_map"] = n_cam.permute(0, 3, 1, 2).contiguous()

        return out
