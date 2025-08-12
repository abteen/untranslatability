#!/bin/bash

seen=unseen
ttype=raw

for seen in unseen seen; do
	for lang in fa vi hi; do
		for split in test; do
			for steps in 25 50 100 250; do
			mkdir -p mtft_analysis/final_mt_results/${seen}/nllb_finetune_${steps}/en_${lang}/cache/
			python nllb_scripts/query_nllb.py \
				--working_directory mtft_analysis/final_mt_results/${seen}/nllb_finetune_${steps}/en_${lang}/ \
				--cache_dir mtft_analysis/final_mt_results/${seen}/nllb_finetune_${steps}/en_${lang}/cache/ \
				--sample_df mtft_analysis/output3/en_${lang}/finalized/en_${lang}_${seen}_translation_${split}.tsv \
				--output_name en_${lang}-nllb_finetune_${steps}-mtft-${seen}-translation-${split} \
				--translation_type raw \
				--lang ${lang} \
				--save_col_suffix \
				--model_name /rc_scratch/abeb4417/mtft_nllb_finetune_mt/nllb-200-distilled-600m/en_${lang}/${steps}/final_model/ \
				--tokenizer_name facebook/nllb-200-distilled-600M
done
done
done
done

# seen=unseen
# ttype=raw

# for seen in unseen seen; do
# 	for lang in fa vi hi; do
# 		for split in test; do
# 			for steps in 0; do
# 			mkdir -p mtft_analysis/final_mt_results/${seen}/nllb_finetune_${steps}/en_${lang}/cache/
# 			python nllb_scripts/query_nllb.py \
# 				--working_directory mtft_analysis/final_mt_results/${seen}/nllb_finetune_${steps}/en_${lang}/ \
# 				--cache_dir mtft_analysis/final_mt_results/${seen}/nllb_finetune_${steps}/en_${lang}/cache/ \
# 				--sample_df mtft_analysis/output3/en_${lang}/finalized/en_${lang}_${seen}_translation_${split}.tsv \
# 				--output_name en_${lang}-nllb_finetune_${steps}-mtft-${seen}-translation-${split} \
# 				--translation_type raw \
# 				--lang ${lang} \
# 				--save_col_suffix \
# 				--model_name facebook/nllb-200-distilled-600M \
# 				--tokenizer_name facebook/nllb-200-distilled-600M
# done
# done
# done
# done