import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import from_networkx
import networkx as nx
import numpy as np

# Prepare the graph based on H
def prepare_graph(H):
    G = nx.Graph()
    n = len(H)
    for i in range(n):
        for j in range(n):
            if H[i][j] != 0:
                G.add_edge(i + n, j, weight=H[i][j])  # Offset for check nodes
    data = from_networkx(G)
    edge_attr = torch.tensor([[H[i][j], 0.0, 0.0] for i, j in G.edges], dtype=torch.float32)  # Initialize edge features
    return data.edge_index, edge_attr

# Define GNN-based LDLC decoder
class LDLCGNNDecoder(MessagePassing):
    def __init__(self, H, num_iterations=3):
        super(LDLCGNNDecoder, self).__init__(aggr='mean')  # Use mean aggregation
        self.H = torch.tensor(H, dtype=torch.float32)
        self.num_iterations = num_iterations
        self.message_mlp = nn.Sequential(
            nn.Linear(5, 64),  # Input features: [mean, variance, H[i,j], variable node value, direction flag]
            nn.ReLU(),
            nn.Linear(64, 2)  # Output features: [updated mean, variance]
        )

    def forward(self, y, edge_index, edge_attr, variable_node_values):
        # Only variable node values are used
        node_features = variable_node_values

        # Iterative updates
        for _ in range(self.num_iterations):
            edge_attr = self.propagate(edge_index, x=node_features, edge_attr=edge_attr, edge_index=edge_index)
        return edge_attr

    def message(self, x_i, x_j, edge_attr, edge_index):
        # Determine direction: 1 for variable-to-check, 0 for check-to-variable
        direction_flag = (edge_index[0] < edge_index[1]).float().unsqueeze(-1)
        # Combine source node, edge features, and direction
        combined_features = torch.cat([x_j, edge_attr, direction_flag], dim=-1)
        return self.message_mlp(combined_features)

    def update(self, aggr_out):
        # Edge features directly updated
        return aggr_out

# Define LDPC system
class LDPCSystem(nn.Module):
    def __init__(self, H, num_iterations=3):
        super(LDPCSystem, self).__init__()
        self.H = torch.tensor(H, dtype=torch.float32)
        self.decoder = LDPCGNNDecoder(H, num_iterations)

    def forward(self, y, edge_index, edge_attr, variable_node_values):
        edge_attr = self.decoder(y, edge_index, edge_attr, variable_node_values)
        return edge_attr

# Example usage
H = [[1, 0, 0, 0.5, 0, 0, -0.25, 0],
     [0.25, 1, 0, 0, 0, 0, 0, -0.5],
     [0, 0.5, 1, 0, 0, 0, 0, 0.25],
     [0, 0, 0.25, 1, 0, 0, -0.5, 0],
     [0.5, 0, 0, 0, 1, -0.25, 0, 0],
     [0, 0, 0.5, 0.25, 0, 1, 0, 0],
     [0, -0.25, 0, 0, 0.5, 0, 1, 0],
     [0, 0, 0, 0, -0.25, 0.5, 0, 1]]

# Generate dataset of y and b
num_samples = 1000
dataset = []
for _ in range(num_samples):
    b = torch.randint(low=-1, high=1, size=(8, 1), dtype=torch.float32)  # Random integer vector
    noise = torch.randn(8, 1)  # Random noise
    V = abs(np.linalg.det(np.linalg.inv(H))) ** (1/4)
    vnr = np.arange(0, 4.5, 0.5)
    v_n = ((V / (2 * np.pi * np.exp(1))) * 10 ** (-vnr / 10))

    # Generate y based on noise variance
    y = torch.linalg.solve(torch.tensor(H, dtype=torch.float32), b) + noise * torch.sqrt(torch.tensor(v_n[0]))
    dataset.append((y, b))

# Prepare fixed variable node values
variable_node_values = torch.cat([y, torch.full_like(y, v_n[0])], dim=-1)  # Variable nodes initialized with y and variance

# Prepare graph
data_edge_index, data_edge_attr = prepare_graph(H)

# Define system and optimizer
system = LDPCSystem(H)
optimizer = optim.Adam(system.parameters(), lr=0.001)

# Training loop
num_epochs = 100
for epoch in range(num_epochs):
    optimizer.zero_grad()

    # Sample from dataset
    sample_y, sample_b = dataset[epoch % len(dataset)]

    edge_attr = system(sample_y, data_edge_index, data_edge_attr, variable_node_values)

    # Compute x by averaging edge means for each variable node
    num_variable_nodes = len(H[0])
    x = torch.zeros(num_variable_nodes)
    for i in range(num_variable_nodes):
        connected_edges = (data_edge_index[1] == i).nonzero(as_tuple=True)[0]
        x[i] = edge_attr[connected_edges, 0].mean()

    # Compute reconstructed b and loss
    reconstructed_b = torch.matmul(torch.tensor(H, dtype=torch.float32), x.unsqueeze(1))
    loss = torch.norm(reconstructed_b - sample_b.squeeze())  # Loss function based on H * x

    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")



