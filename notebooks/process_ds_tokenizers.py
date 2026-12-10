from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from bs4 import BeautifulSoup
import numpy as np

def extract_carolina_typology_scheme(meta):
    soup = BeautifulSoup(meta, 'xml')
    catRefs = soup.find_all('catRef')
    if len(catRefs) > 0:
        for catRef in catRefs:
            if catRef.get('scheme') == '#Carolina_typology':
                return catRef.get('target')
    return 'No Carolina_typology found'

def hf_count_tokens(tokenizer):
    def count_tokens(batch):
        encodings = tokenizer.encode_batch(batch['text'], add_special_tokens=False)
        generated_counts = [np.int32(len(tokens.ids)) for tokens in encodings]
        original_counts = [np.int32(len(text.split())) for text in batch['text']]
        carolina_typology_schemes = [extract_carolina_typology_scheme(soup) for soup in batch['meta']]
        ratio = list(np.array(generated_counts) / np.array(original_counts))
        return {'generated_counts': generated_counts, 'original_counts': original_counts, 'carolina_typology_schemes': carolina_typology_schemes, 'ratio': ratio}
    return count_tokens

def process_batch_dataset_with_tokenizer(ds, model_name):
    tokenizer_path = hf_hub_download(
        repo_id=model_name, 
        filename="tokenizer.json"
    )
    
    tokenizer = Tokenizer.from_file(tokenizer_path)
    hf_count_tokens_model = hf_count_tokens(tokenizer)

    ratios = ds.map(hf_count_tokens_model, batched=True, batch_size=1000, num_proc=32, remove_columns=['text', 'meta'])
    print(f"Processed {len(ratios)} samples from dataset with tokenizer for model: {model_name}")
    ratios.save_to_disk(f"../data/ratios_{model_name.split('/')[-1]}")


if __name__ == "__main__":
    corpus = "carolina-c4ai/corpus-carolina"
    carolina = load_dataset(corpus, trust_remote_code=True)
    model_names = [
        "unb-labia/BERTomelo-ModernBERT-Base-v1",
        "Tropic-AI/moBERTo",
        "Itau-Unibanco/NorBERTo-base",
        "amadeusai/modernJabuticaBERT-Base-8k"
    ]

    for model_name in model_names:
        process_batch_dataset_with_tokenizer(carolina['corpus'], model_name)

