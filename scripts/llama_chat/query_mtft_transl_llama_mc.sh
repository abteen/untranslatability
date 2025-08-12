#!/bin/bash

exp=zero-shot
# model=nllb_base
seen=seen

for model_num in 25 50 100 1000 5000; do
	model=nllb_finetune_${model_num}
	for lang_pair in fa vi hi; do
		fold=mtft_analysis/final_results/${seen}-qa/${model}/en_${lang_pair}/translation/
		for eval_lang in ${lang_pair}; do
			for split in test; do
					echo ${lang_pair} ${eval_lang} ${seed}

					python bloom_scripts/bloom_inference.py \
					--bloom_params configs/final_configs/bloomz-text/default_params.yaml \
					--exp_conf configs/final_configs/bloomz-text/exp.yaml \
					--input_conf configs/final_configs/bloomz-text/input_format.yaml \
					sample_df=${fold}en_${lang_pair}_${eval_lang}-${model}-mtft-${seen}-${split}.tsv \
					working_directory=mtft_analysis/final_llm_results/bloom/${seen}/${model}/en_${lang_pair}/ \
					output_name=en-${lang_pair}-${eval_lang}-${model}-bloom-${seen}-${split} \
					lang=en translation_type=cq

			done
		done
	done
done