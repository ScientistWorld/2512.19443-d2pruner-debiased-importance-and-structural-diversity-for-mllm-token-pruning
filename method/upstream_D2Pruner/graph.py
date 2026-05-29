import torch
import torch.nn.functional as F

def select_diverse_tokens_with_pivots(tokens, R, image_attention_score, similarity_threshold=0.8, pivot_ratio=0.7, spatial_weight=0.5, l1_weight=0, div_weight=0):
    N = tokens.size(0)
    device = tokens.device
    
    norm_tokens = F.normalize(tokens, p=2, dim=1)
    sim_matrix = torch.mm(norm_tokens, norm_tokens.t())
      spatial_adj = torch.zeros_like(sim_matrix)
    
    for idx in range(N):
        row, col = divmod(idx, n)
        neighbors = []
        if row > 0:
            neighbors.append((row-1)*n + col)
        if row < n-1:
            neighbors.append((row+1)*n + col)
        if col > 0:
            neighbors.append(row*n + (col-1))
        if col < n-1:
            neighbors.append(row*n + (col+1))

        if row > 0 and col > 0:
            neighbors.append((row-1)*n + (col-1))
        if row > 0 and col < n-1:
            neighbors.append((row-1)*n + (col+1))
        if row < n-1 and col > 0:
           neighbors.append((row+1)*n + (col-1))
        if row < n-1 and col < n-1:
            neighbors.append((row+1)*n + (col+1))
        for nb in neighbors:
            spatial_adj[int(idx), int(nb)] = 1

    sim_matrix = (1-spatial_weight)*sim_matrix + spatial_weight * spatial_adj

    adj_matrix = sim_matrix > similarity_threshold
    adj_matrix.fill_diagonal_(False)
    
    num_pivots = max(1, int(R * pivot_ratio))
    pivot_list, composite_scores = select_comprehensive_pivots(
        tokens, image_attention_score, sim_matrix, num_pivots, l1_weight, div_weight
    )
    pivot_tensor = torch.tensor(pivot_list, device=device, dtype=torch.long)


    score_dtype = composite_scores.dtype
    min_val = torch.finfo(score_dtype).min

    selected_indices = torch.zeros(R, dtype=torch.long, device=device)
    selected_mask = torch.zeros(N, dtype=torch.bool, device=device)
    
    selected_indices[:num_pivots] = pivot_tensor
    selected_mask[pivot_tensor] = True
    
    candidate_scores = composite_scores.clone()

    candidate_scores[pivot_tensor] = min_val

    pivot_neighbors_mask = torch.any(adj_matrix[pivot_tensor], dim=0)
    candidate_scores[pivot_neighbors_mask] = min_val

    remaining = R - num_pivots
    current_selection_count = num_pivots

    for i in range(remaining):
        node = torch.argmax(candidate_scores)

        if candidate_scores[node] <= min_val + 1:
            break
            
        selected_indices[current_selection_count] = node
        selected_mask[node] = True
        current_selection_count += 1

        candidate_scores[node] = min_val
        candidate_scores[adj_matrix[node]] = min_val

    if current_selection_count < R:
        remaining_scores = composite_scores.clone()
        remaining_scores[selected_mask] = -float('inf') 
        
        num_needed = R - current_selection_count
        _, top_indices = torch.topk(remaining_scores, num_needed)
        
        selected_indices[current_selection_count:] = top_indices

    return selected_indices

def select_comprehensive_pivots(tokens, attention_scores, sim_matrix, num_pivots, l1_weight,div_weigth):

    N = tokens.size(0)
    device = tokens.device

    l1_norms = torch.norm(tokens, p=1, dim=1)

    similarity_sums = sim_matrix.sum(dim=1)
    
    def normalize(x):
        x_min = x.min()
        x_max = x.max()
        return (x - x_min) / (x_max - x_min + 1e-7)
    
    norm_l1 = normalize(l1_norms)
    norm_attn = normalize(attention_scores)
    norm_div = 1.0 - normalize(similarity_sums) 
    
    composite_scores = l1_weight*norm_l1 + (1-l1_weight-div_weigth)*norm_attn + div_weigth*norm_div

    _, top_indices = torch.topk(composite_scores, num_pivots)

    return top_indices.tolist(),composite_scores

