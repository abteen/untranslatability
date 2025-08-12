#!/bin/bash

seen=seen

# for lang in fa vi hi; do
# 	for split in test; do
# 		for steps in 25 50 100 1000 5000; do
# 		mkdir -p mtft_analysis/final_results/${seen}-qa/nllb_finetune_${steps}/en_${lang}/cache/
# 		python nllb_scripts/query_nllb.py \
# 			--working_directory mtft_analysis/final_results/${seen}-qa/nllb_finetune_${steps}/en_${lang}/ \
# 			--cache_dir mtft_analysis/final_results/${seen}-qa/nllb_finetune_${steps}/en_${lang}/cache/ \
# 			--sample_df mtft_analysis/output2/en_${lang}/finalized/en_${lang}_${lang}_${seen}_${split}.tsv \
# 			--output_name en_${lang}_${lang}-nllb_finetune_${steps}-mtft-${seen}-${split} \
# 			--translation_type all \
# 			--lang ${lang} \
# 			--model_name /rc_scratch/abeb4417/mtft_nllb_finetune/nllb-200-distilled-600m/en_fa/${steps}/final_model/ \
# 			--tokenizer_name facebook/nllb-200-distilled-600M
# done
# done
# done

for lang in fa vi hi; do
	for split in test; do
	steps=base
		mkdir -p mtft_analysis/final_results/${seen}-qa/nllb_finetune_${steps}/en_${lang}/cache/
		python nllb_scripts/query_nllb.py \
			--working_directory mtft_analysis/final_results/${seen}-qa/nllb_finetune_${steps}/en_${lang}/ \
			--cache_dir mtft_analysis/final_results/${seen}-qa/nllb_finetune_${steps}/en_${lang}/cache/ \
			--sample_df mtft_analysis/output2/en_${lang}/finalized/en_${lang}_${lang}_${seen}_${split}.tsv \
			--output_name en_${lang}_${lang}-nllb_finetune_${steps}-mtft-${seen}-${split} \
			--translation_type all \
			--lang ${lang} \
			--model_name facebook/nllb-200-distilled-600M \
			--tokenizer_name facebook/nllb-200-distilled-600M
done
done