#!/bin/bash

exp=zero-shot

for lang_pair in hi; do
	fold=final_dataset/en-${lang_pair}/test/
	for eval_lang in en ${lang_pair}; do
		for seed in 42 925 998; do
				echo ${lang_pair} ${eval_lang} ${seed}
				echo ${fold}en_${lang_pair}_${eval_lang}-${seed}-mc-test.tsv

				python bloom_scripts/bloom_inference.py \
				--bloom_params configs/final_configs/bloomz-text/default_params.yaml \
				--exp_conf configs/final_configs/bloomz-text/exp.yaml \
				--input_conf configs/final_configs/bloomz-text/input_format.yaml \
				sample_df=${fold}en_${lang_pair}_${eval_lang}-${seed}-mc-test.tsv \
				working_directory=final_results/zero_shot_results/bloom/en-${lang_pair} \
				output_name=en-${lang_pair}-${eval_lang}-bloom-${seed}-${exp} \
				lang=${eval_lang} 

		done
	done
done