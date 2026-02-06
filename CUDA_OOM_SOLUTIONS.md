# CUDA OOM Solutions for Trace Dataset

## Quick Fixes (Try These First)

### Solution 1: Clear CUDA Cache Before Training

Add this at the start of your training script:

```python
import torch
import gc

# Clear CUDA cache
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()
```

### Solution 2: Add Memory Cleanup in Training Loop

For entity-level training (trace dataset), add cleanup after each graph:

```python
# In your training loop, after processing each graph:
for i in range(n_train):
    g = load_entity_level_dataset(dataset_name, 'train', i).to(device)
    model.train()
    loss = model(g)
    loss /= n_train
    optimizer.zero_grad()
    epoch_loss += loss.item()
    loss.backward()
    optimizer.step()
    
    # ADD THESE LINES:
    del g, loss  # Explicitly delete
    torch.cuda.empty_cache()  # Clear CUDA cache
```

### Solution 3: Reduce Batch Size for Edge Sampling

The threshold at line 164 samples edges. For trace (large graphs), reduce it:

```python
# In autoencoder_graphsage_denosing.py, line 164
# Change from:
threshold = min(10000, g.num_nodes())

# To:
threshold = min(5000, g.num_nodes())  # Reduce from 10000 to 5000
```

## Permanent Fix: Optimize compute_loss Method

Modify the compute_loss method to be more memory efficient:

```python
def compute_loss(self, g):
    # Feature Reconstruction with Denoising
    pre_use_g, (noise_nodes, keep_nodes) = self.encoding_denoising(g, self._noise_rate, self._noise_std)
    pre_use_x = pre_use_g.ndata['attr'].to(pre_use_g.device)
    use_g = pre_use_g
    enc_rep, all_hidden = self.encoder(use_g, pre_use_x, return_hidden=True)
    
    # Use torch.no_grad() for concatenation to save memory
    with torch.no_grad():
        enc_rep = torch.cat(all_hidden, dim=1)
    enc_rep.requires_grad_(True)  # Re-enable gradients
    
    rep = self.encoder_to_decoder(enc_rep)
    recon = self.decoder(pre_use_g, rep)
    
    x_init = g.ndata['attr'][noise_nodes]
    x_rec = recon[noise_nodes]
    loss = self.criterion(x_rec, x_init)

    # Structural Reconstruction with reduced memory
    threshold = min(5000, g.num_nodes())  # Reduced threshold
    
    negative_edge_pairs = dgl.sampling.global_uniform_negative_sampling(g, threshold)
    positive_edge_pairs = random.sample(range(g.number_of_edges()), min(threshold, g.number_of_edges()))
    positive_edge_pairs = (g.edges()[0][positive_edge_pairs], g.edges()[1][positive_edge_pairs])
    
    # Process in smaller chunks if still OOM
    sample_src = enc_rep[torch.cat([positive_edge_pairs[0], negative_edge_pairs[0]])].to(g.device)
    sample_dst = enc_rep[torch.cat([positive_edge_pairs[1], negative_edge_pairs[1]])].to(g.device)
    y_pred = self.edge_recon_fc(torch.cat([sample_src, sample_dst], dim=-1)).squeeze(-1)
    y = torch.cat([torch.ones(len(positive_edge_pairs[0])), torch.zeros(len(negative_edge_pairs[0]))]).to(g.device)
    
    loss += self._lambda_weight * self.recon_loss(y_pred, y)
    
    # Clean up intermediate tensors
    del enc_rep, sample_src, sample_dst, y_pred, y
    
    return loss
```

## Recommended Approach

1. **First**, try Solution 1 + Solution 2 (add cache clearing)
2. **If still OOM**, apply Solution 3 (reduce threshold to 5000)
3. **If still issues**, use torch.cuda.set_per_process_memory_fraction(0.8) to limit memory

## Check Current Memory Usage

Add this to see memory usage:

```python
import torch

if torch.cuda.is_available():
    print(f"GPU Memory Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
```

## Why This Happens

The trace dataset has large graphs. The issue likely appeared because:
- Accumulation of CUDA cache across experiments
- The `g.clone()` operation temporarily doubles graph memory
- Multiple concatenations hold references longer than needed

The lambda parameter itself adds NO additional memory overhead - it's just multiplying a scalar.
