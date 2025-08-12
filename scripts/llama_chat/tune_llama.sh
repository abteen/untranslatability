#!/bin/bash

sys_prompt=data/prompts/chatgpt_sp_tune
input_prompt=data/prompts/chatgpt_prompt_tune

iterator=0
lang=en

fold=final_dataset/en-en/test/

#NEED TO DO A DOUBLE FOR LOOP TO GET COMBINATION NOT READ LINE BY LINE
while IFS= read -r prompt <&3; do
 while IFS= read -r sp <&4; do

	for temperature in 0.3 0.6; do

		torchrun --nproc_per_node 1 llama_scripts/query_llama_chat_mc.py \
		--exp_conf configs/llama/exp.yaml \
		--input_conf configs/llama/input_format_mc_no_sys.yaml \
		sample_df=${fold}/en_en_en-42-mc-test.tsv \
		working_directory=final_results/prompt_tuning/llama_13_prompt_tuning/en-${lang} \
		output_name=en_${lang}_en_llama13_42_prompt_tune_${temperature}_${iterator} \
		lang=en max_gen_len=50 input_prompt="${prompt}" system_prompt="${sp}" \
        checkpoint_dir=/rc_scratch/abeb4417/llama_downloads/llama-2-13b-chat-single/ \
        temperature=${temperature}


		((iterator+=1))
	done;
done 4<"$sys_prompt"
done 3<"$input_prompt"

exec 3<&-
exec 4<&-