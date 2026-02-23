from PIL import Image
import numpy as np
import torchvision.transforms as T
import torch




# 3. Create the Quadtree

### Conventions
# Square bottom left is 0, and go anticlockwise
# therefore indices are, bottom left -> 0 bottom right -> 1 top right -> 2 top left -> 4
# Verts is a numpy array of arrays (because we need to manipulate these vertices)

class Node:
    def __init__(self, verts, parent_node):
        self.parent_pointer = parent_node
        self.child_node_pointers = []
        self.occupancy = False
        self.vertices = verts
        self.embedding_pointers = []
        self.lower_left, self.top_right = verts[0], verts[2]

    def get_verts_coords(self):
        pass

    def get_verts_embedding(self, vert):
        pass

    def bilineate_point(self, x):
        pass


def build_quadtree(start_node, level=0):
    if level == 5:
        return
    else:
        child_verts_dict = subdivide(start_node)
        occupied_verts_dict = check_occupancy(child_verts_dict)
        # create notes for each square
        nodes = create_child_nodes(occupied_verts_dict, start_node)  # list of child nodes
        start_node.child_node_pointers = nodes
        for node in nodes:
            build_quadtree(node, level + 1)


def subdivide(node):
    # find the center vert
    center_vert = (node.lower_left + node.top_right) / 2
    parent_verts = node.vertices

    bottom_edge_center = (parent_verts[0] + parent_verts[1]) / 2
    right_edge_center = (parent_verts[1] + parent_verts[2]) / 2
    top_edge_center = (parent_verts[2] + parent_verts[3]) / 2
    left_edge_center = (parent_verts[3] + parent_verts[0]) / 2
    square_dict = {}
    square_dict[0] = [parent_verts[0], bottom_edge_center, center_vert, left_edge_center]
    square_dict[1] = [bottom_edge_center, parent_verts[1], right_edge_center, center_vert]
    square_dict[2] = [center_vert, right_edge_center, parent_verts[2], top_edge_center]
    square_dict[3] = [left_edge_center, center_vert, top_edge_center, parent_verts[3]]

    return square_dict


def check_occupancy(verts_dict):
    occupied_verts_list = {}
    for key in verts_dict:
        verts_list = verts_dict[key]
        AA = verts_list[0]  # get the bottom left coordinate
        BB = verts_list[2]  # get the top right coordinate
        if check_occupancy_util(AA, BB):
            occupied_verts_list[key] = verts_dict[key]

    return occupied_verts_list


def check_occupancy_util(AA, BB):
    occupied = False
    for i, coord in enumerate(coords):
        if coord[0] >= AA[0] and coord[0] <= BB[0]:
            if coord[1] >= AA[1] and coord[1] <= BB[1]:
                occupied = True
                break

    return occupied


def create_child_nodes(verts_dict, parent_node):
    child_nodes = list()
    for key in verts_dict:
        node = Node(verts=verts_dict[key], parent_node=parent_node)
        child_nodes.append(node)

    return child_nodes


if __name__ == "__main__":
    # 1. Open an Image
    image = Image.open("Data/sofa_bw.jpg")
    image = np.array(image)

    # 2. Choose random points
    num_random_coords = 2000
    x, y = np.where(image == 255)
    random_coords = np.random.choice(len(x), size=num_random_coords)

    random_x = x[random_coords]
    random_y = y[random_coords]

    coords = np.column_stack((random_x, random_y))

    verts = np.array([[0, 0], [255, 0], [255, 255], [0, 255]]) # all the points/coordinates should lie in this range
    start_Node = Node(verts=verts, parent_node=None)
    build_quadtree(start_Node)

