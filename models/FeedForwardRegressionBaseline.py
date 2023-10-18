import torch
import torch.nn as nn
from typing import Dict
from b3dDataset import InputDataKeys, OutputDataKeys
import argparse

class FeedForwardBaseline(nn.Module):
    dofs: int
    window_size: int
    hidden_size: int

    def __init__(self, args: argparse.Namespace, dofs: int):
        super(FeedForwardBaseline, self).__init__()
        self.dofs = dofs
        self.window_size = args.window_size
        self.hidden_size = args.hidden_size
        self.feature_names = args.features
        # Compute input and output sizes

        # For input, we need each dof, for position and velocity and acceleration, for each frame in the window, and then also the COM acceleration for each frame in the window
        input_size = dofs
        if InputDataKeys.PELVIS_POS in args.features:
            input_size += 3
        input_size *= args.window_size 
        # For output, we have four foot-ground contact classes (foot 1, foot 2, both, neither)
        output_size = 1

        self.dropout1 = nn.Dropout(args.dropout_prob)
        self.fc1 = nn.Linear(input_size, args.hidden_size, dtype=torch.float32, device=args.device)
        self.dropout2 = nn.Dropout(args.dropout_prob)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(args.hidden_size, output_size, dtype=torch.float32, device=args.device)
        
    def forward(self, input: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Get the position, velocity, and acceleration tensors
        flattened_input_list = []
        for key in input:
            if key in self.feature_names:
                flattened_input_list.append(input[key].flatten(start_dim=-2))
        flattened_input = torch.cat(flattened_input_list, dim=-1)
        # Actually run the forward pass
        x = self.dropout1(flattened_input)
        x = self.fc1(x)
        x = self.dropout2(x)
        x = self.relu(x)
        x = self.fc2(x)
        
        return x

class GRFPredictor(nn.Module):
    def __init__(self, args: argparse.Namespace, dofs: int):
        super(GRFPredictor, self).__init__()
        self.grf = nn.ModuleList([FeedForwardBaseline(args, dofs) for _ in range(6)])
    
    def forward(self, input: Dict[str, torch.Tensor])  -> torch.Tensor:
        outputs = []
        for i in range(6):
            outputs.append(self.grf[i].forward(input))
        output = torch.cat(outputs, dim=1)
        return output
    
class DynamicsPredictor(nn.Module):
    def __init__(self, args: argparse.Namespace, dofs: int):
        super(DynamicsPredictor, self).__init__()
        self.grf_predictor = GRFPredictor(args, dofs)
        # self.com_acc_predictor = 
    
    def forward(self, input: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Now we need to split the output into the different components
        output_dict: Dict[str, torch.Tensor] = {}
        output_dict[OutputDataKeys.CONTACT_FORCES] = self.grf_predictor(input)
        
        return output_dict

if __name__ == "__main__":
    print(FeedForwardBaseline(19, 5))
    print(GRFPredictor(19, 5))
    print(DynamicsPredictor(19, 5))