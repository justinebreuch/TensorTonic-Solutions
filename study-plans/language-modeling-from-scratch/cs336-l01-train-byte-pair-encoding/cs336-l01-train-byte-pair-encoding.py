from collections import Counter

Pair = tuple[int, int]
Merges = list[list[int]]
Vocab = list[list[list[int]]]
Chunks = list[list[int]]

def merge(chunks: Chunks, pair: Pair, next_id: int) -> Chunks:
    for chunk_idx, chunk in enumerate(chunks):
        new_chunk = []
        byte_idx = 0
        while byte_idx < len(chunk):
            byte_token = chunk[byte_idx]
            if byte_idx+1 < len(chunk) and (chunk[byte_idx], chunk[byte_idx+1]) == pair:
                new_chunk.append(next_id)
                byte_idx += 1
            else:
                new_chunk.append(chunk[byte_idx])
            byte_idx += 1    
        chunks[chunk_idx] = new_chunk
    return chunks
    
def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    # To get base vocabulary you do bytes([i]) for i in range(256)
    vocab: Vocab = [bytes([i]) for i in range(256)]
    merges: Merges = []

    # This is a list of list of byte tokens
    chunks_of_byte_tokens: Chunks = [list(word.encode('utf-8')) for word in corpus]

    for new_id in range(256, vocab_size):
        next_merges: Merges = []
        byte_token_pairs: Counter[Pair] = Counter()
        for byte_tokens in chunks_of_byte_tokens:
            # Aggregate all the chunks into one Counter
            byte_token_pairs.update(zip(byte_tokens, byte_tokens[1:])) 
        if not byte_token_pairs:
            break
        
        next_pair_of_byte_tokens = max(byte_token_pairs, key=lambda pair: (byte_token_pairs[pair], vocab[pair[0]], vocab[pair[1]]))
        left, right = next_pair_of_byte_tokens
        chunks_of_byte_tokens = merge(chunks_of_byte_tokens, next_pair_of_byte_tokens, new_id)
        
        vocab.append(vocab[left] + vocab[right])
        merges.append([*next_pair_of_byte_tokens, new_id])    
    return {"vocab": [[i, list(vocab[i])] for i in range(256, len(vocab))], "merges": merges}
