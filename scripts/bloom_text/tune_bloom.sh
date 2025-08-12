#!/bin/bash

input_prompt=data/prompts/bloomz_text/bloomz_prompt_tune
answer_prompt=data/prompts/bloomz_text/bloomz_ap_tune

iterator=0
lang=en

fold=final_dataset/en-en/test/

#NEED TO DO A DOUBLE FOR LOOP TO GET COMBINATION NOT READ LINE BY LINE
while IFS= read -r prompt <&3; do
 while IFS= read -r ap <&4; do

	for temperature in 0.3 0.6; do

		python bloom_scripts/bloom_inference.py \
		--bloom_params configs/final_configs/bloomz-text/default_params.yaml \
		--exp_conf configs/final_configs/bloomz-text/exp.yaml \
		--input_conf configs/final_configs/bloomz-text/input_format.yaml \
		sample_df=${fold}/en_en_en-42-mc-test.tsv \
		working_directory=final_results/prompt_tuning/bloomz_text_prompt_tuning/en-${lang} \
		output_name=en_${lang}_en_bloomz_text_42_prompt_tune_${temperature}_${iterator} \
		lang=en max_gen_len=50 input_prompt="${prompt}" answer_prompt="${ap}" \
        temperature=${temperature}

		((iterator+=1))
	done;
done 4<"$answer_prompt"
done 3<"$input_prompt"

exec 3<&-
exec 4<&-