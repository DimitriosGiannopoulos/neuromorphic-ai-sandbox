import torch
import torch.nn as nn
from typing import Tuple

class LIFNeuron(nn.Module):
    """
    Leaky Integrate-and-Fire (LIF) Neuron Model implementation in PyTorch.
    """
    def __init__(self, tau: float = 2.0, threshold: float = 1.0, decay: float = 0.9):
        super(LIFNeuron, self).__init__()
        self.tau = tau
        self.threshold = threshold
        self.decay = decay

    def forward(self, input_current: torch.Tensor, mem_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Membrane potential integration with exponential decay
        mem_state = mem_state * self.decay + input_current
        
        # Spike generation via threshold check
        spikes = (mem_state >= self.threshold).float()
        
        # Reset membrane potential after spike
        mem_state = mem_state * (1.0 - spikes)
        
        return spikes, mem_state

class NeuromorphicSNN(nn.Module):
    """
    Spiking Neural Network Architecture for Temporal Pattern Recognition.
    """
    def __init__(self, input_dim: int = 128, hidden_dim: int = 256, output_dim: int = 10, num_steps: int = 20):
        super(NeuromorphicSNN, self).__init__()
        self.num_steps = num_steps
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.lif1 = LIFNeuron()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.lif2 = LIFNeuron()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, num_steps, input_dim)
        batch_size = x.size(0)
        
        # Initialize membrane potentials
        mem1 = torch.zeros(batch_size, self.fc1.out_features, device=x.device)
        mem2 = torch.zeros(batch_size, self.fc2.out_features, device=x.device)
        
        spike_record = []

        for t in range(self.num_steps):
            cur1 = self.fc1(x[:, t, :])
            spk1, mem1 = self.lif1(cur1, mem1)
            
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            
            spike_record.append(spk2)

        return torch.stack(spike_record, dim=1)

def run_simulation():
    print("[+] Initializing Neuromorphic SNN Architecture...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = NeuromorphicSNN().to(device)
    dummy_input = torch.randn(8, 20, 128).to(device) # Batch=8, TimeSteps=20, Features=128
    
    print(f"[+] Running Simulation on device: {device}")
    output_spikes = model(dummy_input)
    
    total_spikes = output_spikes.sum().item()
    print(f"[✓] Simulation Completed successfully!")
    print(f"[📊] Output Spike Tensor Shape: {output_spikes.shape}")
    print(f"[⚡] Total Generated Spikes Across Time Windows: {int(total_spikes)}")

if __name__ == "__main__":
    run_simulation()
