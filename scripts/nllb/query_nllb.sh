#!/bin/bash


for seed in 42 925 998; do

	for lang in fa vi; do
			mkdir -p final_dataset/en-${lang}/translate_test/nllb_rerun/cache/
			python nllb_scripts/query_nllb.py \
				--working_directory final_dataset/en-${lang}/translate_test/nllb_rerun/ \
				--cache_dir final_dataset/en-${lang}/translate_test/nllb_rerun/cache/ \
				--sample_df final_dataset/en-${lang}/test/en_${lang}_${lang}-${seed}-mc-test.tsv \
				--output_name en_${lang}_${lang}-nllb2_all-${seed}-mc-test \
				--translation_type all \
                --lang ${lang} 
	done
done