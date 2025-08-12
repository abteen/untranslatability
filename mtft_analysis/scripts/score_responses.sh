#!/bin/bash

# # BLOOM TEXT
# for lang in hi; do 
# 	for f in final_results/zero_shot_results/bloom/en-${lang}/bloomz_response/*.tsv ; do
# 		echo ${lang} $f 
# 		python score_responses_mc.py \
# 			--working_directory final_results/zero_shot_results/bloom/en-${lang}/bloomz_response/ \
# 			--input_tsv ${f} \
# 			--output_dir scores/ \
# 			--llm bloom
# 	done

# done

# BLOOM TEXT translated
for lang in fa vi hi; do
	for seen in seen unseen; do
		for model in pt; do
		for f in final_llm_results/bloom/${seen}-qa/${model}/en_${lang}/bloomz_response/*.tsv ; do
			echo ${lang} $f 
			python score_responses_mc.py \
				--working_directory final_llm_results/bloom/${seen}-qa/${model}/en_${lang}/bloomz_response/ \
				--input_tsv ${f} \
				--output_dir scores/ \
				--llm bloom
	done
	done
	done
done







