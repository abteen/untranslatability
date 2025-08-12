#!/bin/bash

for lang in hi; do

	mkdir -p final_dataset/en-${lang}/translate_test/google_translate/cache/

	for seed in 42 925 998; do

			python google_translate.py \
				--working_directory final_dataset/en-${lang}/translate_test/google_translate/ \
				--cache_dir final_dataset/en-${lang}/translate_test/google_translate/cache/ \
				--sample_df final_dataset/en-${lang}/test/en_${lang}_${lang}-${seed}-mc-test.tsv \
				--output_name en_${lang}_${lang}-gt_all-${seed}-mc-test \
				--translation_type all

	done
done