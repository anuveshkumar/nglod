'''From the DeepSDF repository https://github.com/facebookresearch/DeepSDF'''
# !/usr/bin/env python3

import logging
import numpy as np
import plyfile
import skimage.measure
import time
import torch
from pytorch3d.io import save_obj
import pickle

filtered_point_ids = []
point_embs = []

def Z(root_node, point_indices, max_level, points, vertex_embeddings):
    """
    return the point indices and it's corresponding embeddings at a level
    """
    if root_node.level == max_level:
        if len(point_indices) == 0:
            return
        for point_id in point_indices:
            filtered_point_ids.append(point_id)
            temp_node = root_node
            emb = None
            while temp_node is not None:
                level_emb = temp_node.trilineate_embeddings_index(point_id, points, embedding_volume=vertex_embeddings)
                if emb is None:
                    emb = level_emb
                else:
                    emb += level_emb
                temp_node = temp_node.parent_pointer
            point_embs.append(emb)
    else:
        for node in root_node.child_node_pointers:
            points_in, points_out = node.check_occupancy_batch(point_indices, points)
            Z(node, points_in, max_level, points, vertex_embeddings)
            point_indices = points_out
            if len(points_out) == 0:
                break


def create_mesh(decoder, return_mesh=False, filename=None, N=256, max_batch=32 ** 3, offset=None, scale=None,
                all_levels=False, embedding_volume=None, SVO_RNode=None, max_level=5):
    object_filename = filename


    # NOTE: the voxel_origin is actually the (bottom, left, down) corner, not the middle
    voxel_origin = [-1, -1, -1]
    voxel_size = 2.0 / (N - 1)

    overall_index = torch.arange(0, N ** 3, 1, out=torch.LongTensor())
    samples = torch.zeros(N ** 3, 4)

    # transform first 3 columns
    # to be the x, y, z index
    samples[:, 2] = overall_index % N
    samples[:, 1] = (overall_index.long() / N) % N
    samples[:, 0] = ((overall_index.long() / N) / N) % N

    # transform first 3 columns
    # to be the x, y, z coordinate
    samples[:, 0] = (samples[:, 0] * voxel_size) + voxel_origin[2]
    samples[:, 1] = (samples[:, 1] * voxel_size) + voxel_origin[1]
    samples[:, 2] = (samples[:, 2] * voxel_size) + voxel_origin[0]

    num_samples = N ** 3

    samples.requires_grad = False

    head = 0

    while head < num_samples:
        print(head)
        sample_subset = samples[head: min(head + max_batch, num_samples), 0:3]

        Z(root_node=SVO_RNode, point_indices=np.array(list(range(len(sample_subset)))),
          max_level=max_level, points=sample_subset, vertex_embeddings=embedding_volume)
        # fill all the values with 1
        samples[head: min(head + max_batch, num_samples), 3] = 10
        if len(filtered_point_ids) == 0:
            head += max_batch
            continue
        print(len(filtered_point_ids))
        sample_subset = sample_subset[np.array(filtered_point_ids)]
        embs_tensor = torch.vstack(point_embs)
        sample_subset = torch.cat((sample_subset, embs_tensor), dim=1)
        samples[filtered_point_ids, 3] = (decoder[f'lod_{max_level}'](sample_subset)).squeeze().detach().cpu()
        head += max_batch
        filtered_point_ids.clear()
        point_embs.clear()

    sdf_values = samples[:, 3]

    sdf_values = sdf_values.reshape(N, N, N)

    # print("sampling takes: %f" % (end - start))

    if return_mesh is False:
        max_sdf = sdf_values.max()
        min_sdf = sdf_values.min()

        if all_levels:
            for level in np.linspace(min_sdf, max_sdf, 20):
                verts, faces = convert_sdf_samples_to_mesh(sdf_values.data.cpu(), voxel_origin, voxel_size, offset,
                                                           scale, level=level)
                verts = torch.Tensor(verts)
                faces = torch.Tensor(faces.copy())
                save_obj(object_filename + str(level) + ".obj", verts=verts, faces=faces)
        else:
            verts, faces = convert_sdf_samples_to_mesh(sdf_values.data.cpu(), voxel_origin, voxel_size, offset, scale,
                                                       level=0.0)
            verts = torch.Tensor(verts)
            faces = torch.Tensor(faces.copy())
            save_obj(object_filename + "_zero_level.obj", verts=verts, faces=faces)
        return
    else:
        verts, faces = convert_sdf_samples_to_mesh(sdf_values.data.cpu(), voxel_origin, voxel_size, offset, scale)

        k = ((verts[:, 2] - voxel_origin[2]) / voxel_size).astype(int)
        j = ((verts[:, 1] - voxel_origin[1]) / voxel_size).astype(int)
        i = ((verts[:, 0] - voxel_origin[0]) / voxel_size).astype(int)
        # find points around
        next_samples = i * N * N + j * N + k
        next_samples_ip = np.minimum(i + 1, N - 1) * N * N + j * N + k
        next_samples_jp = i * N * N + np.minimum(j + 1, N - 1) * N + k
        next_samples_kp = i * N * N + j * N + np.minimum(k + 1, N - 1)
        next_samples_im = np.maximum(i - 1, 0) * N * N + j * N + k
        next_samples_jm = i * N * N + np.maximum(j - 1, 0) * N + k
        next_samples_km = i * N * N + j * N + np.maximum(k - 1, 0)

        next_indices = np.concatenate((next_samples, next_samples_ip, next_samples_jp, next_samples_kp, next_samples_im,
                                       next_samples_jm, next_samples_km))

        return verts, faces, samples, next_indices


def convert_sdf_samples_to_mesh(
        pytorch_3d_sdf_tensor,
        voxel_grid_origin,
        voxel_size,
        offset=None,
        scale=None,
        level=0.0,
):
    """
    Convert sdf samples to vertices,faces

    :param pytorch_3d_sdf_tensor: a torch.FloatTensor of shape (n,n,n)
    :voxel_grid_origin: a list of three floats: the bottom, left, down origin of the voxel grid
    :voxel_size: float, the size of the voxels
    :ply_filename_out: string, path of the filename to save to

    This function is adapted from https://github.com/facebookresearch/DeepSDF
    """

    numpy_3d_sdf_tensor = pytorch_3d_sdf_tensor.numpy()

    verts, faces, normals, values = skimage.measure.marching_cubes(
        numpy_3d_sdf_tensor, level=level, spacing=[voxel_size] * 3, method = 'lorensen'
    )

    # transform from voxel coordinates to camera coordinates
    # note x and y are flipped in the output of marching_cubes
    mesh_points = np.zeros_like(verts)
    mesh_points[:, 0] = voxel_grid_origin[0] + verts[:, 0]
    mesh_points[:, 1] = voxel_grid_origin[1] + verts[:, 1]
    mesh_points[:, 2] = voxel_grid_origin[2] + verts[:, 2]

    # apply additional offset and scale
    if scale is not None:
        mesh_points = mesh_points / scale
    if offset is not None:
        mesh_points = mesh_points - offset

    # return mesh
    return mesh_points, faces


