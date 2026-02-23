import torch
import numpy as np
import math
import pyrr
H = W = 32

FOV = torch.Tensor([(np.pi / 180) * 45])
def polar2cart(r, theta, phi):
    return np.array([
        r * math.sin(theta) * math.cos(phi),
        r * math.sin(theta) * math.sin(phi),
        r * math.cos(theta)
    ])


def cameraToWorld(look_from, look_to=np.array([0, 0, 0]), tmp=np.array([0, 1, 0])):
    c2w = [0] * 4
    forward = (look_from - look_to) / np.linalg.norm(look_from - look_to)
    right = np.cross(tmp, forward)
    up = np.cross(forward, right)
    c2w[0] = right
    c2w[1] = up
    c2w[2] = forward
    c2w[3] = look_from
    return torch.Tensor(np.array(c2w))


def get_rays():
    y, x = torch.meshgrid(torch.linspace(0, W - 1, W), torch.linspace(0, H - 1, H))
    x_ndc = (x + 0.5) / W
    y_ndc = (y + 0.5) / H
    imageAspectRatio = W / H
    x_screen = (2 * x_ndc - 1) * imageAspectRatio * torch.tan(FOV)
    y_screen = (1 - 2 * y_ndc) * torch.tan(FOV)
    z_screen = torch.ones_like(y_screen) * - 1
    ray_origin = torch.zeros((H * W), 3)
    ray_dir = torch.stack([x_screen, y_screen, z_screen], dim=-1).view(H * W, -1) - ray_origin
    # ray_dir_norm = torch.div(ray_dir, ray_dir.norm(dim=1).unsqueeze(1))
    # camera_position = polar2cart(2, 2, 2)
    c2w = cameraToWorld(np.array([0, 0, 2]))  # camera position
    ray_origin_transformed = c2w[3, :].expand((H * W), 3)
    ray_dir_transformed = ray_dir @ c2w[:3, :] # - c2w[3, :]  # rotate and translate the direction vectors
    # normalize transfor
    ray_dir_norm = torch.div(ray_dir_transformed, ray_dir_transformed.norm(dim=1).unsqueeze(1))
    Rays = torch.stack((ray_origin_transformed, ray_dir_norm), dim=1)
    return Rays


rays = get_rays()
aabb = np.array([[-1., -1., -1.], [1., 1., 1.]])
x = 0
for ray in rays:
    ray = ray.numpy()
    output = pyrr.geometric_tests.ray_intersect_aabb(ray, aabb)
    if output is not None:
        x += 1
        print(output)

print(x)