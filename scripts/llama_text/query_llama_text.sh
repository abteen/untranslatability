#!/bin/bash

params=$1
exp=zero-shot

for lang_pair in ca de fa vi; do
	fold=final_dataset/en-${lang_pair}/test/
	for eval_lang in en ${lang_pair}; do
		for seed in 42 925 998; do
			for tnas in "-tnas" ""; do

				echo ${lang_pair} ${eval_lang} ${seed}
				echo ${fold}en_${lang_pair}_${eval_lang}-${seed}${tnas}-mc-test.tsv

				torchrun --nproc_per_node 1 llama_scripts/query_llama_text_mc.py \
				--llama_params configs/final_configs/llama${params}-text/default_params.yaml \
				--exp_conf configs/final_configs/llama${params}-text/exp.yaml \
				--input_conf configs/final_configs/llama${params}-text/input_format.yaml \
				sample_df=${fold}en_${lang_pair}_${eval_lang}-${seed}${tnas}-mc-test.tsv \
				working_directory=final_results/zero_shot_results/llama${params}-text/en-${lang_pair} \
				output_name=en-${lang_pair}-${eval_lang}-llama${params}-${seed}${tnas}-${exp} \
				lang=${eval_lang} 

			done
		done
	done
done