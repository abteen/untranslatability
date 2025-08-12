#!/bin/bash

exp=zero-shot

for lang_pair in hi; do
	fold=final_dataset/en-${lang_pair}/test/
	for eval_lang in en ${lang_pair}; do
		for seed in 42 925 998; do

				echo ${lang_pair} ${eval_lang} ${seed}
				echo ${fold}en_${lang_pair}_${eval_lang}-${seed}-mc-test.tsv

				python chatgpt_scripts/query_chatgpt_mc.py \
				--params configs/final_configs/chatgpt/default_params.yaml \
				--exp_conf configs/final_configs/chatgpt/exp.yaml \
				--input_conf configs/final_configs/chatgpt/input_format.yaml \
				sample_df=${fold}en_${lang_pair}_${eval_lang}-${seed}-mc-test.tsv \
				working_directory=final_results/zero_shot_results/chatgpt/en-${lang_pair} \
				output_name=en-${lang_pair}-${eval_lang}-chatgpt-${seed}-${exp} \
				lang=${eval_lang} 

		done
	done
done