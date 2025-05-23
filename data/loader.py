import torch
from torch_geometric.data import Data, Batch
from torch_geometric.loader import NeighborLoader, LinkNeighborLoader, DataLoader
from typing import Union, List, Optional, Callable
from torch_geometric.utils import add_self_loops, to_networkx, from_networkx
from collections import OrderedDict
import networkx as nx
from torch_scatter import scatter_sum
import numpy as np
from collections import deque

class ExtractNodeLoader(NeighborLoader):
    def __init__(self, data,
                 num_neighbors,
                 input_nodes=None,
                 input_time=None,
                 replace: bool = False,
                 subgraph_type='directional',
                 disjoint: bool = False,
                 temporal_strategy: str = 'uniform',
                 time_attr: Optional[str] = None,
                 weight_attr=None,
                 transform: Optional[Callable] = None,
                 transform_sampler_output: Optional[Callable] = None,
                 is_sorted: bool = False,
                 filter_per_worker: bool = False,
                 neighbor_sampler=None,
                 capacity: int = 1000,               
                 max_cycle_samples: int = 3,  # Limit the number of cycle samples per node
                 max_sequence_samples: int = 3,  # Limit the number of sequence samples per node
                 max_depth_cycle: int = 3,  # Maximum depth for cycle sampling
                 sequence_length: int = 4,  # Length of the sequence
                 **kwargs):
        super(ExtractNodeLoader, self).__init__(
            data, num_neighbors, input_nodes, input_time, replace, subgraph_type,
            disjoint, temporal_strategy, time_attr, weight_attr, transform,
            transform_sampler_output, is_sorted, filter_per_worker, neighbor_sampler,
            **kwargs
        )
        self.cache = LRUCache(capacity=capacity)
        self.max_cycle_samples = max_cycle_samples
        self.max_sequence_samples = max_sequence_samples
        self.max_depth_cycle = max_depth_cycle
        self.sequence_length = sequence_length

    def sample_sequence(self, start_node, sequence_length=5):
        """BFS sampling sequence, limit length"""
        sequence = [start_node]
        queue = deque([start_node])  # Use queue to extend BFS

        while len(sequence) < sequence_length and queue:
            node = queue.popleft()
            neighbors = self.data.edge_index[1][self.data.edge_index[0] == node]

            for neighbor in neighbors:
                if neighbor not in sequence:
                    queue.append(neighbor)
                    sequence.append(neighbor)

        return sequence    

    def __iter__(self):
        for key, data in enumerate(super().__iter__()):
            data.edge_index = add_self_loops(data.edge_index, num_nodes=data.num_nodes)[0]
            if key in self.cache:
                data = self.cache.get(key)
            else:
                tree_list = []
                cycle_list = []
                sequence_list = []
                subset, sub_edge_index = data.n_id, data.edge_index
                G = to_networkx(Data(edge_index=sub_edge_index, num_nodes=subset.shape[0]))
                for m, seed_node in enumerate(data.n_id[:data.batch_size]):
                    sorted_edges = sorted(list(nx.bfs_tree(G, m).edges()))
                    tG = nx.Graph()
                    tG.add_edges_from(sorted_edges)
                    tree_edge_index = from_networkx(tG).edge_index
                    del tG
                    
                    # Sample cycle through BFS, limit maximum length to 3, start and end nodes are the same
                    sorted_edges = sorted(list(nx.bfs_edges(G, m)))  # Get all edges starting from node m
                    tG = nx.Graph()

                    # Sample up to 3 nodes to form a cycle
                    max_edges = sorted_edges[:3-1]  # Limit to sampling up to 3-1 edges to form a cycle
                    tG.add_edges_from(max_edges)

                    # Check if a cycle is formed, start and end nodes are the same
                    cycle_nodes = list(tG.nodes)
                    if len(cycle_nodes) == 3 and cycle_nodes[0] == cycle_nodes[-1]:
                        cycle_edge_index = from_networkx(tG).edge_index  # Get edge_index after cycle is formed
                    else:
                        # If no cycle, use sequence instead
                        sequence = self.sample_sequence(m, sequence_length=3)  # Use sequence instead of cycle
                        cycle_edge_index = from_networkx(nx.Graph([(sequence[i], sequence[i + 1]) for i in range(len(sequence) - 1)])).edge_index

                    del tG  # Delete intermediate graph, free memory
                    # Sample sequence
                    sorted_edges_sequence = sorted(list(nx.bfs_edges(G, m)))  # Get all edges starting from node m (sorted)
                    tG = nx.Graph()

                    # Limit maximum length of sequence to L
                    L=5
                    max_edges = sorted_edges_sequence[:L-1]  # Limit to sampling up to L-1 edges
                    tG.add_edges_from(max_edges)
                    sequence_edge_index = from_networkx(tG).edge_index  # Convert NetworkX graph to PyTorch Geometric edge_index
                    del tG

                    tree_list.append(Data(edge_index=tree_edge_index, num_nodes=subset.shape[0], seed_node=seed_node))
                    cycle_list.append(Data(edge_index=cycle_edge_index, num_nodes=subset.shape[0], seed_node=seed_node))
                    sequence_list.append(Data(edge_index=sequence_edge_index, num_nodes=subset.shape[0], seed_node=seed_node))
                batch_tree = Batch.from_data_list(tree_list)
                batch_cycle = Batch.from_data_list(cycle_list)
                batch_sequence = Batch.from_data_list(sequence_list)
                data.batch_tree = batch_tree
                data.batch_cycle = batch_cycle
                data.batch_sequence = batch_sequence

                self.cache.put(key, data)

            yield data

    def clear_cache(self):
        self.cache.clear()


class ExtractLinkLoader(LinkNeighborLoader):
    def __init__(self, data,
                num_neighbors,
                edge_label_index=None,
                edge_label=None,
                edge_label_time=None,
                replace: bool = False,
                subgraph_type='directional',
                disjoint: bool = False,
                temporal_strategy: str = 'uniform',
                neg_sampling=None,
                neg_sampling_ratio: Optional[Union[int, float]] = None,
                time_attr: Optional[str] = None,
                 weight_attr=None,
                transform: Optional[Callable] = None,
                transform_sampler_output: Optional[Callable] = None,
                is_sorted: bool = False,
                filter_per_worker: bool = False,
                neighbor_sampler=None,
                capacity: int = 1000, **kwargs):
        super(ExtractLinkLoader, self).__init__(
            data, num_neighbors, edge_label_index, edge_label, edge_label_time, replace, subgraph_type, disjoint, temporal_strategy,
            neg_sampling, neg_sampling_ratio, time_attr, weight_attr, transform, transform_sampler_output, is_sorted,
            filter_per_worker, neighbor_sampler, **kwargs
        )
        self.cache = LRUCache(capacity=capacity)


    def sample_sequence(self, start_node, sequence_length=5):
        """BFS sampling sequence, limit length"""
        sequence = [start_node]
        queue = deque([start_node])  # Use queue to extend BFS

        while len(sequence) < sequence_length and queue:
            node = queue.popleft()
            neighbors = self.data.edge_index[1][self.data.edge_index[0] == node]

            for neighbor in neighbors:
                if neighbor not in sequence:
                    queue.append(neighbor)
                    sequence.append(neighbor)

        return sequence    

    def __iter__(self):
        for key, data in enumerate(super().__iter__()):
            data.batch_size = self.batch_size
            data.edge_index = add_self_loops(data.edge_index, num_nodes=data.num_nodes)[0]
            # Check if key exists in cache, if so, directly retrieve cycle from cache to avoid recalculation
            if key in self.cache:
                data = self.cache.get(key)
            else:
                tree_list = []
                cycle_list = []
                sequence_list = []
                subset, sub_edge_index = data.n_id, data.edge_index
                G = to_networkx(Data(edge_index=sub_edge_index, num_nodes=subset.shape[0]))
                for m, seed_node in enumerate(data.n_id[:data.batch_size]):
                    # Sample tree graph through BFS algorithm
                    sorted_edges = sorted(list(nx.bfs_tree(G, m).edges()))
                    tG = nx.Graph()
                    tG.add_edges_from(sorted_edges)
                    tree_edge_index = from_networkx(tG).edge_index
                    del tG
                    
                    # Sample cycle through BFS, limit maximum length to 3, start and end nodes are the same
                    sorted_edges = sorted(list(nx.bfs_edges(G, m)))  # Get all edges starting from node m
                    tG = nx.Graph()

                    # Sample up to 3 nodes to form a cycle
                    max_edges = sorted_edges[:3-1]  # Limit to sampling up to 3-1 edges to form a cycle
                    tG.add_edges_from(max_edges)

                    # Check if a cycle is formed, start and end nodes are the same
                    cycle_nodes = list(tG.nodes)
                    if len(cycle_nodes) == 3 and cycle_nodes[0] == cycle_nodes[-1]:
                        cycle_edge_index = from_networkx(tG).edge_index  # Get edge_index after cycle is formed
                    else:
                        # If no cycle, use sequence instead
                        sequence = self.sample_sequence(m, sequence_length=3)  # Use sequence instead of cycle
                        cycle_edge_index = from_networkx(nx.Graph([(sequence[i], sequence[i + 1]) for i in range(len(sequence) - 1)])).edge_index

                    del tG  # Delete intermediate graph, free memory


                    # Sample sequence
                    sorted_edges_sequence = sorted(list(nx.bfs_edges(G, m)))  # Get all edges starting from node m (sorted)
                    tG = nx.Graph()

                    # Limit maximum length of sequence to L
                    L=5
                    max_edges = sorted_edges_sequence[:L-1]  # Limit to sampling up to L-1 edges
                    tG.add_edges_from(max_edges)
                    sequence_edge_index = from_networkx(tG).edge_index  # Convert NetworkX graph to PyTorch Geometric edge_index
                    del tG

                    tree_list.append(Data(edge_index=tree_edge_index, num_nodes=subset.shape[0], seed_node=seed_node))
                    cycle_list.append(Data(edge_index=cycle_edge_index, num_nodes=subset.shape[0], seed_node=seed_node))
                    sequence_list.append(Data(edge_index=sequence_edge_index, num_nodes=subset.shape[0], seed_node=seed_node))
                batch_tree = Batch.from_data_list(tree_list)
                batch_cycle = Batch.from_data_list(cycle_list)
                batch_sequence = Batch.from_data_list(sequence_list)
                data.batch_tree = batch_tree
                data.batch_cycle = batch_cycle
                data.batch_sequence = batch_sequence

                self.cache.put(key, data)

            yield data

    def clear_cache(self):
        self.cache.clear()


class ExtractGraphLoader(DataLoader):
    def __init__(self,
                 dataset,
                 batch_size: int = 1,
                 shuffle: bool = False,
                 follow_batch=None,
                 exclude_keys=None,
                 capacity: int = 1000,
                 centroid_num: int = 10,
                 **kwargs,
                 ):
        super(ExtractGraphLoader, self).__init__(
            dataset,
            batch_size,
            shuffle,
            follow_batch,
            exclude_keys,
            ** kwargs,
        )
        self.cache = LRUCache(capacity=capacity)
        self.cn = centroid_num

    def __iter__(self):
        for key, data in enumerate(super().__iter__()):
            data.edge_index = add_self_loops(data.edge_index, num_nodes=data.num_nodes)[0]
            if key in self.cache:
                data = self.cache.get(key)
            else:
                tree_list = []
                ptr = torch.ones(data.num_nodes)
                num_per_G = scatter_sum(ptr, data.batch).long().numpy()
                n_id = np.arange(data.num_nodes)
                subset = []
                cur = 0
                for i in num_per_G:
                    subset.append(np.random.choice(n_id[cur: cur + i], self.cn, replace=False))
                    cur += i
                subset = np.concatenate(subset, axis=0)
                G = to_networkx(Data(edge_index=data.edge_index, num_nodes=data.num_nodes))
                for m, seed_node in enumerate(subset):
                    sorted_edges = sorted(list(nx.bfs_tree(G, seed_node).edges()))
                    tG = nx.Graph()
                    tG.add_edges_from(sorted_edges)
                    tree_edge_index = from_networkx(tG).edge_index
                    del tG
                    tree_list.append(Data(edge_index=tree_edge_index, num_nodes=subset.shape[0], seed_node=seed_node))
                batch_tree = Batch.from_data_list(tree_list)
                data.batch_tree = batch_tree
                self.cache.put(key, data)
            yield data


class LRUCache:
    def __init__(self, capacity: int):
        self.cache = OrderedDict()
        self.capacity = capacity

    def get(self, key: int) -> int:
        if key not in self.cache:
            return None
        else:
            self.cache.move_to_end(key)
            return self.cache[key]

    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def __contains__(self, item):
        return item in self.cache