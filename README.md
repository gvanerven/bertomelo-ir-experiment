# BERTomelo IR Experiment

Dataset: https://huggingface.co/datasets/unicamp-dl/quati
         https://huggingface.co/datasets/Shitao/MLDR


GigaVerbo filtered (More then 1024*1.20)
Total words: 85.453.140.539
Average words by records: 2503.47

python train_rerank.py --model_name_or_path unb-labia/BERTomelo-ModernBERT-Base-8k-Experimental --train_output_dir ./output-rerank/train-bertomelo-modernbert-base-8k-ft-rerank-ptbr --output_dir ./output-rerank/bertomelo-modernbert-base-8k-ft-rerank-ptbr --dataset_dir ./data/mmarco-portuguese --num_train_epochs 1 --per_device_train_batch_size 64 --learning_rate 1e-5 --attn_implementation flash_attention_2 --bf16 --save_strategy "best" --eval_size 100000

accelerate launch --num_machines 1 --mixed_precision bf16 --multi_gpu --num_processes 2 train_rerank_acc.py --model_name_or_path amadeusai/modernJabuticaBERT-Base-8k --train_output_dir ./output-rerank/train-modernJabuticaBERT-Base-8k-rerank-eval-500k --output_dir ./output-rerank/modernJabuticaBERT-Base-8k-rerank-eval-500k --dataset_dir ./data/mmarco-portuguese --num_train_epochs 1 --per_device_train_batch_size 16 --learning_rate 1e-6 --attn_implementation flash_attention_2 --logging_steps 10000 --save_steps 10000 --eval_steps 10000 --save_strategy "best" --bf16 --eval_size 500000

MMARCO-PT: 39780811 rows