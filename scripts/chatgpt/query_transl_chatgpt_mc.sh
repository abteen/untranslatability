#!/bin/bash

exp=zero-shot
translation_system=nllb

for lang_pair in fa vi; do
	fold=final_dataset/en-${lang_pair}/translate_test/nllb/translation/
	for eval_lang in ${lang_pair}; do
		for seed in 42 925 998; do

				echo ${lang_pair} ${eval_lang} ${seed}
				echo ${fold}en_${lang_pair}_${eval_lang}-${seed}-mc-test.tsv

				python chatgpt_scripts/query_chatgpt_mc.py \
				--params configs/final_configs/chatgpt/default_params.yaml \
				--exp_conf configs/final_configs/chatgpt/exp.yaml \
				--input_conf configs/final_configs/chatgpt/input_format.yaml \
				sample_df=${fold}en_${lang_pair}_${eval_lang}-nllb2_all-${seed}-mc-test.tsv \
				working_directory=final_results/zero_shot_results/chatgpt/translated/nllb2/en-${lang_pair} \
				output_name=en-${lang_pair}-${eval_lang}-nllb2_cq-chatgpt-${seed}-tnas-${exp} \
				lang=en translation_type=cq

		done
	done
done

