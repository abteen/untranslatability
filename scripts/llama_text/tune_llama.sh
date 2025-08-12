#!/bin/bash

input_prompt=data/prompts/llama_text/llama_prompt_tune
answer_prompt=data/prompts/llama_text/llama_ap_tune

iterator=0
lang=en

fold=final_dataset/en-en/test/

#NEED TO DO A DOUBLE FOR LOOP TO GET COMBINATION NOT READ LINE BY LINE
while IFS= read -r prompt <&3; do
 while IFS= read -r ap <&4; do

	for temperature in 0.3 0.6; do

		torchrun --nproc_per_node 1 llama_scripts/query_llama_text_mc.py \
		--llama_params configs/final_configs/llama13-text/default_params.yaml \
		--exp_conf configs/final_configs/llama13-text/exp.yaml \
		--input_conf configs/final_configs/llama13-text/input_format.yaml \
		sample_df=${fold}/en_en_en-42-mc-test.tsv \
		working_directory=final_results/prompt_tuning/llama_13_text_prompt_tuning/en-${lang} \
		output_name=en_${lang}_en_llama13_text_42_prompt_tune_${temperature}_${iterator} \
		lang=en max_gen_len=50 input_prompt="${prompt}" answer_prompt="${ap}" \
        checkpoint_dir=/rc_scratch/abeb4417/llama_downloads/llama-2-13b-single/ \
        temperature=${temperature}


		((iterator+=1))
	done;
done 4<"$answer_prompt"
done 3<"$input_prompt"

exec 3<&-
exec 4<&-