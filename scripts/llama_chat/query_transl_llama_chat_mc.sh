#!/bin/bash

params=7
exp=zero-shot


for lang_pair in fa vi; do
	fold=final_dataset/en-${lang_pair}/translate_test/nllb/translation/
	for eval_lang in ${lang_pair}; do
		for seed in 42 925 998; do

				echo ${lang_pair} ${eval_lang} ${seed}
				echo ${fold}en_${lang_pair}_${eval_lang}-${seed}-mc-test.tsv

				torchrun --nproc_per_node 1 llama_scripts/query_llama_chat_mc.py \
				--llama_params configs/final_configs/llama${params}-chat/default_params.yaml \
				--exp_conf configs/final_configs/llama${params}-chat/exp.yaml \
				--input_conf configs/final_configs/llama${params}-chat/input_format.yaml \
				sample_df=${fold}en_${lang_pair}_${eval_lang}-nllb2_all-${seed}-mc-test.tsv \
				working_directory=final_results/zero_shot_results/llama${params}-chat/translated/nllb2/en-${lang_pair} \
				output_name=en-${lang_pair}-${eval_lang}-nllb2_cq-llama${params}-${seed}-${exp} \
				lang=en translation_type=cq

		done
	done
done

params=13
exp=zero-shot


for lang_pair in fa vi; do
	fold=final_dataset/en-${lang_pair}/translate_test/nllb/translation/
	for eval_lang in ${lang_pair}; do
		for seed in 42 925 998; do

				echo ${lang_pair} ${eval_lang} ${seed}
				echo ${fold}en_${lang_pair}_${eval_lang}-${seed}-mc-test.tsv

				torchrun --nproc_per_node 1 llama_scripts/query_llama_chat_mc.py \
				--llama_params configs/final_configs/llama${params}-chat/default_params.yaml \
				--exp_conf configs/final_configs/llama${params}-chat/exp.yaml \
				--input_conf configs/final_configs/llama${params}-chat/input_format.yaml \
				sample_df=${fold}en_${lang_pair}_${eval_lang}-nllb2_all-${seed}-mc-test.tsv \
				working_directory=final_results/zero_shot_results/llama${params}-chat/translated/nllb2/en-${lang_pair} \
				output_name=en-${lang_pair}-${eval_lang}-nllb2_cq-llama${params}-${seed}-${exp} \
				lang=en translation_type=cq

		done
	done
done