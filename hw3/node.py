
class Node:

    def __init__(self, is_leaf=False, target=None, partition_attribute=None, most_frequent=None):
        self.is_leaf = is_leaf
        self.target = target
        self.partition_attribute = partition_attribute
        self.children = {}
        self.most_frequent = most_frequent