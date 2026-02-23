import trimesh
import torch
import mesh_to_sdf
from pytorch3d.io import load_obj, save_obj
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.structures import Meshes
import numpy as np



device = 'cpu'

verts, faces, aux = load_obj("sofa.obj")
faces_idx = faces.verts_idx.to(device)
verts = verts.to(device)

# normalize and center the mesh to lie in a sphere of radius 1 centered at 0,0,0
center = verts.mean(0)
verts = verts - center
scale = max(verts.abs().max(0)[0])
verts = verts / scale

save_obj("processed_mesh.obj", verts=verts, faces=faces_idx)  # for trimesh use


tmesh = trimesh.load_mesh('processed_mesh.obj')

### SURFACE SAMPLES 2
# points = mesh_to_sdf.get_surface_point_cloud(tmesh, surface_point_method='sample', sample_point_count=200000).points
# sdf = mesh_to_sdf.mesh_to_sdf(tmesh, points)
# print(np.mean(sdf))
# points_sdf_on_surface = torch.cat((torch.Tensor(points), torch.Tensor(sdf).unsqueeze(1)), dim=1)

#### NEAR SURFACE SAMPLES 2
points, sdf = mesh_to_sdf.sample_sdf_near_surface(tmesh, 250000)
print(np.mean(sdf))
points_sdf_near_surface = torch.cat((torch.Tensor(points), torch.Tensor(sdf).unsqueeze(1)), dim=1)

#### UNIFORM SAMPLES 1
points = np.random.uniform(-1, 1, size=(250000, 3))
sdf = mesh_to_sdf.mesh_to_sdf(tmesh, query_points=points)
print(np.mean(sdf))
points_sdf_uniform = torch.cat((torch.Tensor(points), torch.Tensor(sdf).unsqueeze(1)), dim=1)


# points_sdf = torch.vstack((points_sdf_on_surface, points_sdf_near_surface, points_sdf_uniform))
points_sdf = torch.vstack((points_sdf_near_surface, points_sdf_uniform))

np.savetxt("{}.xyz".format("sofa_resampled"), points_sdf.cpu().numpy())
