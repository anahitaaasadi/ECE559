import tiktoken
import torch
from itertools import combinations
from torch.nn.functional import cosine_similarity as cos_sim

from nanoGPT.model import GPT, GPTConfig 


model = GPT.from_pretrained('gpt2', override_args=dict(dropout=0.0))
model.eval()

common_words = ["dog", "city", "book", "love", "science"]
rare_words = ["xqzt", "blorpt", "thraldor", "uvuvwevwe", "zzzzz"]


def encode(s: str) -> list[int]:
    return tiktoken.get_encoding("gpt2").encode(s, allowed_special={"<|endoftext|>"})


wte_matrix = model.transformer.wte.weight 
all_words = common_words + rare_words
embeddings = {}
for token in all_words:
    token_ids = encode(token)
    embedding = wte_matrix[token_ids[0]]
    embeddings[token] = embedding
    print(f"Token: {token}, ID: {token_ids[0]}, Embedding Vector Shape: {embedding.shape}")
    
    
for token, vec in embeddings.items():
    l2_norm = torch.linalg.norm(vec).item()
    print(f"Token: '{token}', L2 Norm: {l2_norm:.4f}")


common_embeddings = {k: embeddings[k] for k in common_words}
for token_a, token_b in combinations(common_words, 2):
    similarity = cos_sim(common_embeddings[token_a], common_embeddings[token_b], dim=0).item()
    print(f"Similarity between {token_a} and {token_b}: {similarity:.4f}")


rare_embeddings = {k: embeddings[k] for k in rare_words if k in embeddings}
for token_a, token_b in combinations(rare_words, 2):
    similarity = cos_sim(rare_embeddings[token_a], rare_embeddings[token_b], dim=0).item()
    print(f"Similarity between {token_a} and {token_b}: {similarity:.4f}")
    

def generate_text(model: GPT, prompt: str, max_tokens: int, temperature: float, pruning_mask: list[bool] | None = None) -> str:

    start_ids = encode(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device='cpu').unsqueeze(0)
    y = model.generate(x, max_tokens, temperature=temperature, top_k=None, pruning_mask=pruning_mask)
    
    return tiktoken.get_encoding("gpt2").decode(y[0].tolist())

N_LAYERS = model.config.n_layer
PROMPT = "one ring to rule them all,"
MAX_NEW_TOKENS = 100
TEMPERATURE = 0.8

unpruned_response = generate_text(model, PROMPT, MAX_NEW_TOKENS, TEMPERATURE)
print(f"Unpruned response: {unpruned_response}")

even_layers_mask = [i % 2 == 0 for i in range(N_LAYERS)]
pruned_response = generate_text(model, PROMPT, MAX_NEW_TOKENS, TEMPERATURE, pruning_mask=even_layers_mask)
print(f"Response with even layers only: {pruned_response}")

last_half_layers_mask = [True] * (N_LAYERS - N_LAYERS // 2) + [False] * (N_LAYERS // 2)
pruned_response = generate_text(model, PROMPT, MAX_NEW_TOKENS, TEMPERATURE, pruning_mask=last_half_layers_mask)
print(f"Response with the first half of layers only: {pruned_response}")