import json
import math
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pyrr
import seaborn as sns
import torch

from model import FCBlock
from train import load_model

H = W = 32
FOV = torch.Tensor([(np.pi / 180) * 45])

voxel_order_dict = {
    0: [0, 3, 1, 2, 4, 7, 5, 6],
    1: [1, 2, 0, 3, 5, 6, 4, 7],
    2: [2, 1, 3, 0, 6, 5, 7, 4],
    3: [3, 0, 2, 1, 7, 4, 6, 5],
    4: [4, 7, 5, 6, 0, 3, 1, 2],
    5: [5, 6, 4, 7, 1, 2, 0, 3],
    6: [6, 5, 7, 4, 2, 1, 3, 0],
    7: [7, 4, 6, 5, 3, 0, 2, 1]
}


class Ray:
    def __init__(self, origin, direction):
        super(Ray, self).__init__()
        self.origin = origin
        self.direction = direction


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


def polar2cart(r, theta, phi):
    return np.array([
        r * math.sin(theta) * math.cos(phi),
        r * math.sin(theta) * math.sin(phi),
        r * math.cos(theta)
    ])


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
    camera_position = polar2cart(2, 45, 45)
    c2w = cameraToWorld(camera_position)  # camera position
    ray_origin_transformed = c2w[3, :].expand((H * W), 3)
    ray_dir_transformed = ray_dir @ c2w[:3, :]  # - c2w[3, :]  # rotate and translate the direction vectors
    # normalize transfor
    ray_dir_norm = torch.div(ray_dir_transformed, ray_dir_transformed.norm(dim=1).unsqueeze(1))
    Rays = torch.stack((ray_origin_transformed, ray_dir_norm), dim=1)
    return Rays


def intersect(ray, voxel):
    aabb = np.array([voxel.bottom_low_corner.numpy(), voxel.top_high_corner.numpy()])
    entry_hit = pyrr.geometric_tests.ray_intersect_aabb(ray.numpy(), aabb)
    if entry_hit is None:
        return False
    # This ray stepping may get out of the voxel and therefore out of the exit point
    ray_dash = np.array([entry_hit + 0.001 * ray[1].numpy(), ray[1].numpy()])
    exit_hit = pyrr.geometric_tests.ray_intersect_aabb(ray_dash, aabb)
    if exit_hit is None:
        return False
    else:
        return True


def decide(N, level):
    D = []
    for d, Nd in enumerate(N):
        ray_id, voxel_id = Nd
        if intersect(rays[ray_id], voxels[voxel_id]):
            if level == LOD_MAX:
                D.append(1)
            else:
                D.append(len(voxels[voxel_id].child_node_pointers))
        else:
            D.append(0)

    return np.array(D)


def subdivide(N, D):
    B = []
    for d, Nd in enumerate(N):
        if D[d] != 0:
            ray_id, voxel_id = Nd
            for c in orderedchildren(rays[ray_id], voxels[voxel_id]):
                B.append((ray_id, c))

    return np.array(B)


def orderedchildren(ray, voxel):
    ray_origin = ray[0]
    relative_ray = ray_origin - ((voxel.bottom_low_corner - voxel.top_high_corner) / 2)
    quadrant = get_quadrant(relative_ray)
    voxel_order = voxel_order_dict[quadrant]
    voxel_childs = voxel.child_node_pointers
    ordered_index = []
    for voxel_id in voxel_childs:
        ordered_index.append(voxel_order.index(voxels[voxel_id].node_child_index))

    ordered_childs = sorted(zip(voxel_childs, ordered_index), key=lambda x: x[1])
    ordered_childs = [ordered_childs[i][0] for i in range(len(ordered_childs))]
    return ordered_childs


def get_quadrant(point):
    if point[0] < 0 and point[1] < 0 and point[2] < 0:  # [
        return 0
    if point[0] > 0 and point[1] < 0 and point[2] < 0:
        return 1
    if point[0] > 0 and point[1] > 0 and point[2] < 0:
        return 2
    if point[0] < 0 and point[1] > 0 and point[2] < 0:
        return 3
    if point[0] < 0 and point[1] < 0 and point[2] > 0:
        return 4
    if point[0] > 0 and point[1] < 0 and point[2] > 0:
        return 5
    if point[0] >= 0 and point[1] >= 0 and point[2] > 0:
        return 6
    if point[0] < 0 and point[1] > 0 and point[2] > 0:
        return 7


def compactify(N, D):
    return N[np.where(np.array(D) == 1)]


def getSegment(ray, voxel_list):
    hits = []
    for voxel_id in voxel_list:
        voxel = voxels[voxel_id]
        aabb = np.array([voxel.bottom_low_corner.numpy(), voxel.top_high_corner.numpy()])
        entry_hit = pyrr.geometric_tests.ray_intersect_aabb(ray.numpy(), aabb)
        hits.append(entry_hit)
        ray_dash = np.array([entry_hit + 0.001 * ray[1].numpy(), ray[1].numpy()])
        exit_hit = pyrr.geometric_tests.ray_intersect_aabb(ray_dash, aabb)
        hits.append(exit_hit)
        if hits[1] is None or hits[0] is None:
            print('wadu')
    return torch.Tensor(hits)


def getSDF(point, voxel_id, level, embedding_volume):
    voxel = voxels[voxel_id]
    with torch.no_grad():
        emb = voxel.trilineate_embeddings(point, embedding_volume)
        while voxel.parent_pointer is not None:
            voxel = voxels[voxel.parent_pointer]
            emb += voxel.trilineate_embeddings(point, embedding_volume)
        net_in = torch.cat((point, emb)).unsqueeze(0)
        output = network_dict['lod_' + str(level)].forward(net_in).item()
        return output


def getsegmentpositionindex(ray_p, segment):
    index = None
    truth_equal_mat = ray_p == segment
    truth_equal_vec = truth_equal_mat[:, 0] * truth_equal_mat[:, 1] * truth_equal_mat[:, 2]
    index = np.where(truth_equal_vec == True)[0]
    if len(index) > 0:
        return index[-1]

    truth_mat = ray_p <= segment
    truth_vec = truth_mat[:, 0] * truth_mat[:, 1] * truth_mat[:, 2]
    index = np.where(truth_vec[:-1] != truth_vec[1:])[0]
    if len(index) == 1:
        return index.item()
    return None


def adaptiveRayStep(ray_p, segment, vox_i):
    index = getsegmentpositionindex(ray_p, segment)
    if index == None:
        return None
    elif vox_i == index / 2:
        return vox_i
    elif index % 2 == 0:
        return index // 2
    else:
        return (index + 1) // 2


def serializeVoxels(N, level):
    B = []
    for i, voxel in enumerate(N):
        child_pointers = []
        if level == LOD_MAX:
            voxel.child_node_pointers = None
        else:
            for c in voxel.child_node_pointers:
                B.append(c)
                c.parent_pointer = voxel.node_id
                voxels.append(c)
                c.node_id = len(voxels) - 1
                child_pointers.append(c.node_id)
            voxel.child_node_pointers = child_pointers
    return B


def voxels_to_voxelsdict(voxels):
    newVoxels = []
    for voxel in voxels:
        node_dict = {}
        node_dict['bottom_low_corner'] = voxel.bottom_low_corner.tolist()
        node_dict['top_high_corner'] = voxel.top_high_corner.tolist()
        node_dict['vertices'] = voxel.vertices.tolist()
        node_dict['verts_embedding_pointer'] = voxel.verts_embedding_pointer
        node_dict['child_node_pointers'] = voxel.child_node_pointers
        node_dict['parent_pointer'] = voxel.parent_pointer
        node_dict['level'] = voxel.level
        node_dict['node_child_index'] = voxel.node_child_index
        node_dict['node_id'] = voxel.node_id
        newVoxels.append(node_dict)

    return newVoxels


if __name__ == "__main__":
    rays = get_rays()
    LOD_MAX = 0
    feature_dim_svo = 32
    network_dict = {}
    embedding_volume = []
    epsilon = 0.0003

    for i in range(LOD_MAX + 1):
        network_dict['lod_' + str(i)] = FCBlock(in_features=3 + feature_dim_svo, out_features=1, num_hidden_layers=1,
                                                hidden_features=128,
                                                outermost_linear=True, nonlinearity='relu').eval()

    load_path = "Checkpoints/lod_0_time_14_03_11_20_epoch_4_loss_0.0005087686004117131.pth"
    network_dict, embedding_volume, _ = load_model(network_dict=network_dict, embeddings=embedding_volume,
                                                   load_path=load_path)

    R_Node = pickle.load(open("SVO_EV/octree_5.pkl", 'rb'))

    # Ray Voxel Intersection
    rays = get_rays()  # list of rays
    voxels = []  # list of voxels
    voxels.append(R_Node)
    R_Node.node_id = len(voxels) - 1
    Temp = [None] * (LOD_MAX + 2)
    Temp[0] = [R_Node]

    for level in range(LOD_MAX + 1):
        Temp[level + 1] = serializeVoxels(Temp[level], level)

    # populate_voxel_list(R_Node, LOD_MAX)
    LOD_MAX = 0
    N = [None] * (LOD_MAX + 1)
    N[0] = np.array([(ray_id, 0) for ray_id in range(len(rays))])  # (ray, voxel) proposal for ray voxel intersections
    for level in range(LOD_MAX + 1):
        D = decide(N[level], level)
        if level == LOD_MAX:
            N[level] = compactify(N[level], D)
        else:
            N[level + 1] = subdivide(N[level], D)

    # print("done")
    # print(Counter(N[LOD_MAX][:, 0].tolist()))
    print(f"total intersecting rays at level {LOD_MAX}: {len(N[LOD_MAX])}")

    level = 0

    r_v_dict = {i: [] for i in range(len(rays))}
    for ray_id, voxel_id in N[level]:
        r_v_dict[int(ray_id)].append(int(voxel_id))

    xyz = [0.0] * (H * W)

    rays_f = open("deploy/rays.json", 'w')
    voxels_f = open("deploy/voxels.json", 'w')
    embedding_volume_f = open("deploy/embedding_volume.json", 'w')
    ray_vox_intersect_dict_f = open("deploy/ray_vox_intersect_dict.json", 'w')

    json.dump(rays.tolist(), rays_f)
    voxels_json = voxels_to_voxelsdict(voxels)
    json.dump(voxels_json, voxels_f)
    json.dump(torch.stack(embedding_volume).tolist(), embedding_volume_f)
    json.dump(r_v_dict, ray_vox_intersect_dict_f)
    net = network_dict['lod_' + str(LOD_MAX)]
    torch.save(net.state_dict(), f"deploy/{LOD_MAX}_sdf_net.pth")

    ## voxels
    ## ray_voxel_dict
    ## embedding volume
    ## network

    # RENDERING
    i = 0

    for ray_id, ray in enumerate(rays):
        vox_i = t = 0
        voxel_list = r_v_dict[ray_id]
        # see if the ray is intersecting any voxels
        if len(voxel_list) == 0:
            xyz[ray_id] = 0.0
            continue
        print(i)
        i += 1
        # voxel = r_v_dict[ray_id][vox_i]
        segment = getSegment(ray, voxel_list) # get the start, end points of every voxel intersection
        ray_point = segment[vox_i * 2] + t * ray[1]  # ray[0] origin, ray[1] direction
        sdf = getSDF(ray_point, voxel_list[vox_i], level, embedding_volume)
        out = False
        while sdf > epsilon: # epislon = 0.0001
            t += sdf
            ray_point = segment[vox_i * 2] + t * ray[1]  # ray step
            new_vox_i = adaptiveRayStep(ray_point, segment, vox_i) # find the next segment (voxel start end) if exist
            if new_vox_i is None:
                out = True
                break
            elif new_vox_i != vox_i:
                vox_i = new_vox_i
                ray_point = segment[vox_i * 2] # step ray to the to the start of the segment
                t = 0

            sdf = getSDF(ray_point, voxel_list[vox_i], level, embedding_volume)

        if out:
            # print(False)
            xyz[ray_id] = 0.0
        else:
            # print(True)
            xyz[ray_id] = torch.norm(ray[0] - ray_point).item()
    print(xyz)

    xyz = torch.Tensor(xyz).view((H, W)).numpy()
    sns.heatmap(xyz, cmap=sns.color_palette("Spectral_r", as_cmap=True))
    plt.yticks([], [])
    plt.xticks([], [])
    plt.show()
