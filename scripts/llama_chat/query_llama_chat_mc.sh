#!/bin/bash

params=$1
exp=zero-shot


for lang_pair in hi; do
	fold=final_dataset/en-${lang_pair}/test/
	for eval_lang in ${lang_pair}; do
		for seed in 998; do

				echo ${lang_pair} ${eval_lang} ${seed}
				echo ${fold}en_${lang_pair}_${eval_lang}-${seed}${tnas}-mc-test.tsv

				torchrun --nproc_per_node 1 llama_scripts/query_llama_chat_mc.py \
				--llama_params configs/final_configs/llama${params}-chat/default_params.yaml \
				--exp_conf configs/final_configs/llama${params}-chat/exp.yaml \
				--input_conf configs/final_configs/llama${params}-chat/input_format.yaml \
				sample_df=${fold}en_${lang_pair}_${eval_lang}-${seed}-mc-test.tsv \
				working_directory=final_results/zero_shot_results/llama${params}-chat/en-${lang_pair} \
				output_name=en-${lang_pair}-${eval_lang}-llama${params}-${seed}${tnas}-${exp} \
				lang=${eval_lang} 

		done
	done
done