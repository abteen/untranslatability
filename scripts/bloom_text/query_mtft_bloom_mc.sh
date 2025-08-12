#!/bin/bash

exp=zero-shot
# model=nllb_base
seen=unseen

model=pt
	for lang_pair in fa vi hi; do
		fold=mtft_analysis/output2/en_${lang_pair}/finalized/
		for eval_lang in en; do
			for split in dev test; do
					echo ${lang_pair} ${eval_lang} ${seed}

					python bloom_scripts/bloom_inference.py \
					--bloom_params configs/final_configs/bloomz-text/default_params.yaml \
					--exp_conf configs/final_configs/bloomz-text/exp.yaml \
					--input_conf configs/final_configs/bloomz-text/input_format.yaml \
					sample_df=${fold}en_${lang_pair}_${eval_lang}_${seen}_${split}.tsv \
					working_directory=mtft_analysis/final_llm_results/bloom/${seen}-qa/${model}/en_${lang_pair}/ \
					output_name=en-${lang_pair}-${eval_lang}-${model}-bloom-${seen}-${split} \
					lang=en translation_type=none

			done
		done
	done
done