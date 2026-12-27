# 1. Character-level tokenization.
# 2. Vocabulary (stoi, itos).
# 3. Encoding and decoding.
# 4. PyTorch tensors.
# 5. Input-target shifting.
# 6. Random sampling.
# 7. Batch creation.
#
# Transformer Architecutre
#
# 1. Token embeddings
# 2. Positional embeddings
# 3. Query, Key, Value projections
# 4. Scaled dot-product attention
# 5. Causal masking
# 6. Softmax
# 7. Weighted sum of values

import warnings

warnings.filterwarnings("ignore")
import itertools
import math

import torch
import torch.nn as nn

# fetch the location of the dataset file
dataset_location = r"C:\Users\bichi\Desktop\mini-gpt\data\input.txt"

# step 1 open the file with each chat
with open(dataset_location, "r", encoding="utf-8") as dataset:
    # step 2 read the dataset
    content = dataset.read()

# step 3 sort and remove duplicate

# step 3 split the content into words
tokens = content.split()

# step 4 create vocabulary
vocab = sorted(set(tokens))

# step 5 string to integer
stoi = {val: idx for idx, val in enumerate(vocab)}

# step 6 integer to string
itos = dict(enumerate(vocab))

# step 7 encoding text
encoded = [stoi[word] for word in tokens]

# step 8 decoding text
decoded = " ".join(itos[c] for c in encoded)

# step 9 convert the encoded words into tensor and move to the selected device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
encoded_tensor = torch.tensor(encoded, dtype=torch.long).to(device)


block_size = 4  # context window


def get_batch():
    starting_indices = torch.randint(0, len(encoded_tensor) - block_size, (2,))
    input_chunks = []
    target_chunks = []
    for idx in starting_indices:
        input_chunks.append(encoded_tensor[idx : idx + block_size])
        target_chunks.append(encoded_tensor[idx + 1 : idx + block_size + 1])

    x = torch.stack(input_chunks)
    y = torch.stack(target_chunks)

    return x, y


# print("Input:", x)
# print("Target:", y)

# print("Input shape:", x.shape)
# print("Target shape:", y.shape)
# print("Device:", x.device)

# embeddings of the token ids
embedding_dim = 64
vocab_size = len(vocab)
token_embeeding_table = nn.Embedding(vocab_size, embedding_dim).to(device)
position_embedding_table = nn.Embedding(block_size, embedding_dim).to(device)
query = nn.Linear(64, 64).to(device)
key = nn.Linear(64, 64).to(device)
value = nn.Linear(64, 64).to(device)
output_projection_layer = nn.Linear(64, 64).to(device)
layer_normal = nn.LayerNorm(embedding_dim).to(device)
fc1 = nn.Linear(embedding_dim, embedding_dim * 4).to(device)
gelu = nn.GELU()
fc2 = nn.Linear(embedding_dim * 4, embedding_dim).to(device)
vocab_size_logits = nn.Linear(embedding_dim, vocab_size).to(device)
criterion = nn.CrossEntropyLoss()

parameters = itertools.chain(
    token_embeeding_table.parameters(),
    position_embedding_table.parameters(),
    query.parameters(),
    key.parameters(),
    value.parameters(),
    output_projection_layer.parameters(),
    layer_normal.parameters(),
    fc1.parameters(),
    fc2.parameters(),
    vocab_size_logits.parameters(),
)

optimizer = torch.optim.AdamW(parameters, lr=0.001)


for i in range(1000):
    optimizer.zero_grad()
    x, y = get_batch()

    embeddings = token_embeeding_table(x)

    # positional embeddings to give each sentence a sequesnce in which the words are repeating or else gpt will never know the context

    position_ids = torch.arange(block_size, device=device)

    position_embeddings = position_embedding_table(position_ids)

    X = torch.add(embeddings, position_embeddings)

    # multiplying them with weights
    Q = query(X)
    K = key(X)
    V = value(X)

    num_heads = 8
    head_dim = embedding_dim // num_heads

    Q = Q.view(Q.shape[0], Q.shape[1], num_heads, head_dim)
    K = K.view(K.shape[0], K.shape[1], num_heads, head_dim)
    V = V.view(V.shape[0], V.shape[1], num_heads, head_dim)

    Q = Q.transpose(1, 2)
    K = K.transpose(1, 2)
    V = V.transpose(1, 2)

    scores = Q @ K.transpose(-2, -1)
    scores = scores / math.sqrt(head_dim)
    mask = torch.tril(torch.ones(block_size, block_size, device=device))

    scores = scores.masked_fill(
        mask == 0, float("-inf")
    )  # masking so that the next token is not accesible by the transformer
    scores = torch.softmax(scores, dim=-1)

    multi_head = scores @ V

    multi_head = multi_head.transpose(1, 2).contiguous()

    multi_head = multi_head.view(
        multi_head.shape[0], multi_head.shape[1], num_heads * head_dim
    )

    multi_head = output_projection_layer(multi_head)

    X_1 = torch.add(X, multi_head)

    X_1 = layer_normal(X_1)

    residual = X_1

    X_1 = fc1(X_1)

    X_1 = gelu(X_1)

    X_1 = fc2(X_1)

    X_1 = X_1 + residual
    X_1 = layer_normal(X_1)

    X_1 = vocab_size_logits(X_1)

    logits = X_1.reshape(-1, vocab_size)
    targets = y.reshape(-1)

    loss = criterion(logits, targets)

    loss.backward()
    optimizer.step()
    if i % 100 == 0:
        print(f"Step: {i}, Loss: {loss.item():.4f}")


context = torch.tensor([[stoi["The"], stoi["cat"]]], dtype=torch.long, device=device)

generated = context


for _ in range(200):
    context = generated[:, -block_size:]

    embeddings = token_embeeding_table(context)

    position_ids = torch.arange(context.shape[1], device=device)
    position_embeddings = position_embedding_table(position_ids)

    X = embeddings + position_embeddings

    Q = query(X)
    K = key(X)
    V = value(X)

    num_heads = 8
    head_dim = embedding_dim // num_heads

    Q = Q.view(Q.shape[0], Q.shape[1], num_heads, head_dim)
    K = K.view(K.shape[0], K.shape[1], num_heads, head_dim)
    V = V.view(V.shape[0], V.shape[1], num_heads, head_dim)

    Q = Q.transpose(1, 2)
    K = K.transpose(1, 2)
    V = V.transpose(1, 2)

    scores = Q @ K.transpose(-2, -1)
    scores = scores / math.sqrt(head_dim)

    mask = torch.tril(torch.ones(context.shape[1], context.shape[1], device=device))

    scores = scores.masked_fill(mask == 0, float("-inf"))
    scores = torch.softmax(scores, dim=-1)

    multi_head = scores @ V

    multi_head = multi_head.transpose(1, 2).contiguous()

    multi_head = multi_head.view(
        multi_head.shape[0], multi_head.shape[1], num_heads * head_dim
    )

    multi_head = output_projection_layer(multi_head)

    X_1 = X + multi_head
    X_1 = layer_normal(X_1)

    residual = X_1

    X_1 = fc1(X_1)
    X_1 = gelu(X_1)
    X_1 = fc2(X_1)

    X_1 = X_1 + residual
    X_1 = layer_normal(X_1)

    logits = vocab_size_logits(X_1)

    logits = logits[:, -1, :]

    probabilities = torch.softmax(logits, dim=-1)

    next_token = torch.multinomial(probabilities, num_samples=1)

    generated = torch.cat((generated, next_token), dim=1)


generated_text = " ".join(itos[token.item()] for token in generated[0])
print("\nGenerated text:")
print(generated_text)
