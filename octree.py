from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.io import load_obj, save_obj
from pytorch3d.structures import Meshes
import torch
import numpy as np
import pickle
import time

total_nodes = 0


# build the octree
## Convention:
## Top (+y), out(+z), left(+x)
# bottom-left-inside-corner = 0, bottom-right-inside-corner = 1, top-right-inside-corner = 2, top-left-inside-corner = 3
# bottom-left-outside-corner = 3, bottom-right-outside-corner = 5, top-right-outside-corner = 6, top-left-outside-corner = 7
# subdivided cubes have same convention, the order arise from the the corner order

class Node:
    def __init__(self, verts, parent_node, level, node_index):
        self.parent_pointer = parent_node
        self.child_node_pointers = None
        self.vertices = verts
        self.verts_embedding_pointer = [None] * 8
        self.bottom_low_corner, self.top_high_corner = verts[0], verts[6]
        self.level = level # the level of the node
        self.node_child_index = node_index # the index [1-8] of the 8 child nodes
        self.node_id = None

    def trilineate_embeddings_index(self, point_index, points, embedding_volume):
        # figure out all points
        x = points[point_index]
        face_point_left = torch.Tensor([self.bottom_low_corner[0], x[1], x[2]])
        face_point_right = torch.Tensor([self.top_high_corner[0], x[1], x[2]])

        edge_point_left_bottom = torch.Tensor([self.bottom_low_corner[0], self.bottom_low_corner[1], x[2]])
        edge_point_left_top = torch.Tensor([self.bottom_low_corner[0], self.top_high_corner[1], x[2]])

        edge_point_right_bottom = torch.Tensor([self.top_high_corner[0], self.bottom_low_corner[1], x[2]])
        edge_point_right_top = torch.Tensor([self.top_high_corner[0], self.top_high_corner[1], x[2]])

        emb = [embedding_volume[idx] for idx in self.verts_embedding_pointer]
        # linear interpolate all points and get embeddings
        # get edge embeddings
        p1, emb1 = self.linear_interpolation_embeddings(self.vertices[0], self.vertices[4], edge_point_left_bottom,
                                                        emb[0], emb[4])
        p2, emb2 = self.linear_interpolation_embeddings(self.vertices[3], self.vertices[7], edge_point_left_top, emb[3],
                                                        emb[7])
        p3, emb3 = self.linear_interpolation_embeddings(self.vertices[2], self.vertices[6], edge_point_right_top,
                                                        emb[2], emb[6])
        p4, emb4 = self.linear_interpolation_embeddings(self.vertices[1], self.vertices[5], edge_point_right_bottom,
                                                        emb[1], emb[5])

        # get face center embeddings
        q1, emb5 = self.linear_interpolation_embeddings(p1, p2, face_point_left, emb1, emb2)
        q2, emb6 = self.linear_interpolation_embeddings(p3, p4, face_point_right, emb3, emb4)

        _, final_embedding = self.linear_interpolation_embeddings(q1, q2, x, emb5, emb6)

        return final_embedding

    def trilineate_embeddings(self, x, embedding_volume):
        # figure out all points

        face_point_left = torch.Tensor([self.bottom_low_corner[0], x[1], x[2]])
        face_point_right = torch.Tensor([self.top_high_corner[0], x[1], x[2]])

        edge_point_left_bottom = torch.Tensor([self.bottom_low_corner[0], self.bottom_low_corner[1], x[2]])
        edge_point_left_top = torch.Tensor([self.bottom_low_corner[0], self.top_high_corner[1], x[2]])

        edge_point_right_bottom = torch.Tensor([self.top_high_corner[0], self.bottom_low_corner[1], x[2]])
        edge_point_right_top = torch.Tensor([self.top_high_corner[0], self.top_high_corner[1], x[2]])

        emb = [embedding_volume[idx] for idx in self.verts_embedding_pointer]
        # linear interpolate all points and get embeddings
        # get edge embeddings
        p1, emb1 = self.linear_interpolation_embeddings(self.vertices[0], self.vertices[4], edge_point_left_bottom,
                                                        emb[0], emb[4])
        p2, emb2 = self.linear_interpolation_embeddings(self.vertices[3], self.vertices[7], edge_point_left_top, emb[3],
                                                        emb[7])
        p3, emb3 = self.linear_interpolation_embeddings(self.vertices[2], self.vertices[6], edge_point_right_top,
                                                        emb[2], emb[6])
        p4, emb4 = self.linear_interpolation_embeddings(self.vertices[1], self.vertices[5], edge_point_right_bottom,
                                                        emb[1], emb[5])

        # get face center embeddings
        q1, emb5 = self.linear_interpolation_embeddings(p1, p2, face_point_left, emb1, emb2)
        q2, emb6 = self.linear_interpolation_embeddings(p3, p4, face_point_right, emb3, emb4)

        _, final_embedding = self.linear_interpolation_embeddings(q1, q2, x, emb5, emb6)

        return final_embedding

    def linear_interpolation_embeddings(self, p1, p2, p_dash, emb1, emb2):
        d1 = torch.abs(p1 - p_dash).sum()  # all the lines always align with the coordinate axes
        d2 = torch.abs(p2 - p_dash).sum()
        interpolated_embeddings = (d1 / (d1 + d2)) * emb2 + (d2 / (d1 + d2)) * emb1
        return p_dash, interpolated_embeddings

    # def custom_weighted_embeddings(self, point_index):
    #     # parallelize of the set of points that are inside the box
    #     x = points[point_index]  # point index is a list of indices
    #     distance = np.linalg.norm(self.vertices - x, axis=1)
    #     distance = distance.sum() / distance
    #     emb = embeddings[self.verts_embedding_pointer]
    #     final_embedding = emb * distance
    #
    #     return final_embedding
    def check_occupancy(self, point):
        occupied = False
        AAA = self.bottom_low_corner
        BBB = self.top_high_corner
        if AAA[0] <= point[0] <= BBB[0]:
            if AAA[1] <= point[1] <= BBB[1]:
                if AAA[2] <= point[2] <= BBB[2]:
                    occupied = True

        return occupied


    def check_occupancy_batch(self, test_point_indices, points):
        # get the list of points
        test_points = points[test_point_indices]

        # filter points the lie inside and outside this node

        ## Handling edge cases
        # for the surface/corner points, first come first serve ('=')
        # therefore priority will be in the arrangement of the child nodes, which go from bottom left in corner
        # to top left out cube -> arrangement: convention as per the vertices
        truth_matrix = (test_points >= self.bottom_low_corner) * (test_points <= self.top_high_corner)
        truth_vector = truth_matrix[:, 0] * truth_matrix[:, 1] * truth_matrix[:, 2]  # multiply all

        # points_in and points_out are indices
        points_in = torch.where(truth_vector == True)[0]
        points_out = torch.where(truth_vector == False)[0]

        if len(points_in) == 1 and len(points_out) == 1:
            return np.array([test_point_indices[points_in]]), np.array([test_point_indices[points_out]])
        if len(points_in) == 1:
            return np.array([test_point_indices[points_in]]), test_point_indices[points_out]
        if len(points_out) == 1:
            return test_point_indices[points_in], np.array([test_point_indices[points_out]])

        return test_point_indices[points_in], test_point_indices[points_out]


def build_octree(start_node, level=0, level_max=5):
    if level == level_max:
        return
    else:
        child_verts_dict = subdivide(start_node)
        # occupied_verts_dict = check_occupancy(child_verts_dict)
        # create notes for each cube
        nodes = create_child_nodes(child_verts_dict, start_node, level)  # list of child nodes
        start_node.child_node_pointers = nodes
        for i, node in enumerate(nodes):
            # share pointers to embeddings
            # get shared pointers from parent
            get_shared_pointers(node, start_node)

            # get shared pointers from nodes gone by
            for j in range(i):
                neighbour_node = start_node.child_node_pointers[j]
                get_shared_pointers(node, neighbour_node)

            create_new_pointers(node)

            build_octree(node, level + 1, level_max=level_max)


def get_shared_pointers(target_node, neighbour_node):
    target_embs_pointers = target_node.verts_embedding_pointer
    target_verts = target_node.vertices.numpy().tolist()
    neighbour_embs_pointers = neighbour_node.verts_embedding_pointer
    neighbour_verts = neighbour_node.vertices.numpy().tolist()
    shared_verts = [shared_vert for shared_vert in target_verts if shared_vert in neighbour_verts]

    for vert in shared_verts:
        neighbour_vert_index = neighbour_verts.index(vert)
        neighbour_emb_pointer = neighbour_embs_pointers[neighbour_vert_index]

        target_vert_index = target_verts.index(vert)
        target_embs_pointers[target_vert_index] = neighbour_emb_pointer

    target_node.verts_embedding_pointer = target_embs_pointers


def create_new_pointers(node):
    # verts = node.vertices
    embs = node.verts_embedding_pointer
    for id, emb_pointer in enumerate(embs):
        if emb_pointer is None:
            Embedding_Volume.append(torch.Tensor(np.random.randn(32)).requires_grad_())
            embs[id] = len(Embedding_Volume) - 1

    node.verts_embedding_pointer = embs


def subdivide(node):
    # find the center vert
    center_vert = (node.bottom_low_corner + node.top_high_corner) / 2
    parent_verts = node.vertices

    # Face centers # taking bottom-low_left (parent_verts[0]) and top-high-right as references (parent_verts[6])
    back_face_center = (parent_verts[0] + parent_verts[2]) / 2
    left_face_center = (parent_verts[0] + parent_verts[7]) / 2
    front_face_center = (parent_verts[4] + parent_verts[6]) / 2
    right_face_center = (parent_verts[1] + parent_verts[6]) / 2
    bottom_face_center = (parent_verts[0] + parent_verts[5]) / 2
    top_face_center = (parent_verts[3] + parent_verts[6]) / 2

    # Edge centers
    vertical_left_in_edge_center = (parent_verts[0] + parent_verts[3]) / 2
    # vertical_left_out_edge_center = (parent_verts[4] + parent_verts[7]) / 2
    vertical_right_out_edge_center = (parent_verts[5] + parent_verts[6]) / 2
    # vertical_right_in_edge_center = (parent_verts[1] + parent_verts[2]) / 2

    horizontal_bottom_in_edge_center = (parent_verts[0] + parent_verts[1]) / 2
    # horizontal_top_in_edge_center = (parent_verts[2] + parent_verts[3]) / 2
    # horizontal_bottom_out_edge_center = (parent_verts[4] + parent_verts[5]) / 2
    horizontal_top_out_edge_center = (parent_verts[6] + parent_verts[7]) / 2

    in_out_bottom_left_edge_center = (parent_verts[0] + parent_verts[4]) / 2
    # in_out_top_left_edge_center = (parent_verts[3] + parent_verts[7]) / 2
    # in_out_bottom_right_edge_center = (parent_verts[1] + parent_verts[5]) / 2
    in_out_top_right_edge_center = (parent_verts[2] + parent_verts[6]) / 2

    cube_dict = {}
    cube_dict[0] = get_verts_from_opposite_corners(parent_verts[0], center_vert)
    cube_dict[1] = get_verts_from_opposite_corners(horizontal_bottom_in_edge_center, right_face_center)
    cube_dict[2] = get_verts_from_opposite_corners(back_face_center, in_out_top_right_edge_center)
    cube_dict[3] = get_verts_from_opposite_corners(vertical_left_in_edge_center, top_face_center)

    cube_dict[4] = get_verts_from_opposite_corners(in_out_bottom_left_edge_center, front_face_center)
    cube_dict[5] = get_verts_from_opposite_corners(bottom_face_center, vertical_right_out_edge_center)
    cube_dict[6] = get_verts_from_opposite_corners(center_vert, parent_verts[6])
    cube_dict[7] = get_verts_from_opposite_corners(left_face_center, horizontal_top_out_edge_center)

    return cube_dict


def get_verts_from_opposite_corners(lower_corner, upper_corner):
    verts_list = list()

    # AAA = np.array([-1, -1, -1])
    # BBB = np.array([1, 1, 1])
    AAA = lower_corner.numpy()
    BBB = upper_corner.numpy()
    verts_list.append(AAA)  # 0
    verts_list.append(np.array([BBB[0], AAA[1], AAA[2]]))  # 1
    verts_list.append(np.array([BBB[0], BBB[1], AAA[2]]))  # 2
    verts_list.append(np.array([AAA[0], BBB[1], AAA[2]]))  # 3

    verts_list.append(np.array([AAA[0], AAA[1], BBB[2]]))  # 4
    verts_list.append(np.array([BBB[0], AAA[1], BBB[2]]))  # 5
    verts_list.append(BBB)  # 6
    verts_list.append(np.array([AAA[0], BBB[1], BBB[2]]))  # 7

    return torch.Tensor(verts_list)


def check_occupancy(verts_dict):
    occupied_verts_list = {}
    for key in verts_dict:
        verts_list = verts_dict[key]
        AAA = verts_list[0]  # get the bottom left coordinate
        BBB = verts_list[6]  # get the top right coordinate
        if check_occupancy_util(AAA, BBB):
            occupied_verts_list[key] = verts_dict[key]

    return occupied_verts_list


def check_occupancy_util(AAA, BBB, coords):
    occupied = False
    occ_mat = (coords >= AAA) * (coords <= BBB)
    occ_vect = occ_mat[:, 0] * occ_mat[:, 1] * occ_mat[:, 2]
    if True in occ_vect:
        occupied = True

    return occupied


def create_child_nodes(verts_dict, parent_node, level):
    child_nodes = list()
    for key in verts_dict:
        # child node will have level 1 more than parent node

        node = Node(verts=verts_dict[key], parent_node=parent_node, level=level + 1, node_index=key)
        child_nodes.append(node)

    return child_nodes


def countNodes(root):
    if root.child_node_pointers is None:
        return 1
    count = 1
    for child in root.child_node_pointers:
        count += countNodes(child)
    return count


def populate_voxel_list(node):
    if node.child_node_pointers is None:
        return
    else:
        for node in node.child_node_pointers:
            Voxels.append(node)
            populate_voxel_list(node)


# def Z(root_node, point_indices, max_level):
#     """
#     return the point indices and it's corresponding embeddings at a level
#     """
#     if root_node.level == max_level:
#         for point in point_indices:
#             indices_and_embs[point] = []
#             temp_node = root_node
#             while temp_node is not None:
#                 emb = temp_node.trilineate_embeddings(point)
#                 indices_and_embs[point].append(emb)
#                 temp_node = temp_node.parent_pointer
#     else:
#         for node in root_node.child_node_pointers:
#             points_in, points_out = node.check_occupancy_batch(point_indices, points)
#             Z(node, points_in, max_level=max_level)
#             point_indices = points_out
#             if len(points_out) == 0:
#                 break


device = 'cpu'

#### FOR OCT TREE BUILDING
if __name__ == "__main__":
    # load a mesh
    verts, faces, aux = load_obj("sofa.obj")
    faces_idx = faces.verts_idx.to(device)
    verts = verts.to(device)

    # normalize and center the mesh to lie in a sphere of radius 1 centered at 0,0,0
    center = verts.mean(0)
    verts = verts - center

    scale = max(verts.abs().max(0)[0])
    verts = verts / scale
    # save_obj("process_mesh.obj", verts=verts, faces=faces_idx) # save object for training
    # sample points from surface
    mesh = Meshes(verts=[verts], faces=[faces_idx])
    coords = sample_points_from_meshes(mesh, num_samples=1000000)[0]

    Embedding_Volume = []
    AAA = torch.Tensor([-1, -1, -1])
    BBB = torch.Tensor([1, 1, 1])
    verts = get_verts_from_opposite_corners(AAA, BBB)
    all_verts = verts.detach()

    # embeddings.append(np.random.randn(8, 1))

    start_node = Node(verts=verts, parent_node=None, level=0, node_index=0)

    if start_node.parent_pointer is None:
        create_new_pointers(start_node)

    start_time = time.time()
    build_octree(start_node, level_max=5)
    total_time = time.time() - start_time
    Voxels = []
    Voxels.append(start_node)
    populate_voxel_list(start_node)
    print("total_time: " + str(total_time))
    print("embedding_volume_length: " + str(len(Embedding_Volume)))
    print("total_nodes: " + str(countNodes(start_node)))
    print("voxel_length: " + str(len(Voxels)))

    with open("SVO_EV/octree_complete_5.pkl", "wb") as output:
        pickle.dump(start_node, output, pickle.HIGHEST_PROTOCOL)

    with open("SVO_EV/embedding_volume_complete_5.pkl", "wb") as output:
        pickle.dump(Embedding_Volume, output, pickle.HIGHEST_PROTOCOL)

    # what_node = pickle.load(open('SVO_EV/octree_5.pkl', 'rb'))
    # what_embedding = pickle.load(open("SVO_EV/embedding_volume_5.pkl", 'rb'))
    # print("total_nodes: " + str(countNodes(what_node)))
    # print("embedding_volume_length: " + str(len(what_embedding)))
# create embedding dict from all verts
# vert_embedding_map = defaultdict()


# FOR OCTREE FUNCTIONALITY
# points = np.random.uniform(-1, 1, size=(100, 3))  # batch of points
# # node_dict = {key: list() for key in list(range(len(points)))}
# indices_and_embs = defaultdict(None)
# Z(start_node, np.array(list(range(len(points)))), max_level=2)
# print(indices_and_embs)

# can this be parallelized
# for point_index, point in enumerate(points):
#     node_dict[point_index].append(start_node.trilineate_embeddings(point_index))

# change create_node_dict to transform function that takes in a batch of points (b, 3) and returns (b, 32) 32 + 3
#
# create_node_dict(start_node, np.array(list(range(len(node_dict)))))
# print(node_dict)
